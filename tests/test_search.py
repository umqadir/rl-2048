"""Tests for the stage-2 expectimax module (rl2048/search.py).

The batched search is checked against a slow, obviously-correct recursion written
directly from the definition in the module docstring, in the same spirit as
rl2048/reference.py checking rl2048/env.py. The handcrafted arm is checked against the
frozen baselines it must reproduce, and the node counters against brute-force counts.
"""

import numpy as np
import pytest
import torch

from rl2048 import agents
from rl2048 import baselines
from rl2048 import env
from rl2048 import evaluate
from rl2048 import heuristic
from rl2048 import search
from rl2048.model import ValueNet, TrunkConfig

SCALE = 128.0
GAMMA = 1.0


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    model = ValueNet(TrunkConfig(d_model=32, n_layers=2, n_heads=2, mlp_hidden=64))
    model.eval()
    return model


@pytest.fixture(scope="module")
def evaluator(net):
    return search.LearnedLeafEvaluator(net, torch.device("cpu"), chunk=64, dedup=False,
                                       stats=search.SearchStats())


def random_boards(n, rng, fill=10):
    """Boards with `fill` non-empty cells drawn from small exponents, plus the spawn shape."""
    boards = np.zeros((n, 16), dtype=np.int8)
    for i in range(n):
        cells = rng.choice(16, size=fill, replace=False)
        boards[i, cells] = rng.integers(1, 7, size=fill)
    return boards.reshape(n, 4, 4)


# ---------------------------------------------------------------------------
# Reference recursion, one board at a time, straight from the definition.
# ---------------------------------------------------------------------------

def ref_state_value(board, k, value_fn):
    best = -np.inf
    found = False
    for a in range(4):
        after, reward, changed = env.move(board[None], a)
        if not changed[0]:
            continue
        found = True
        if k == 1:
            u = float(value_fn(after[0][None])[0])
        else:
            u = ref_afterstate_value(after[0], k - 1, value_fn)
        best = max(best, float(reward[0]) / SCALE + GAMMA * u)
    return 0.0 if not found else best


def ref_afterstate_value(after, j, value_fn):
    empties = np.nonzero(after.reshape(16) == 0)[0]
    if empties.size == 0:
        return ref_state_value(after, j, value_fn)
    total = 0.0
    for cell in empties:
        for value, prob in ((1, 0.9), (2, 0.1)):
            child = after.reshape(16).copy()
            child[cell] = value
            total += (prob / empties.size) * ref_state_value(child.reshape(4, 4), j, value_fn)
    return total


def ref_action_values(board, depth, value_fn):
    out = np.full(4, -np.inf)
    for a in range(4):
        after, reward, changed = env.move(board[None], a)
        if not changed[0]:
            continue
        if depth == 1:
            u = float(value_fn(after[0][None])[0])
        else:
            u = ref_afterstate_value(after[0], depth - 1, value_fn)
        out[a] = float(reward[0]) / SCALE + GAMMA * u
    return out


@pytest.mark.parametrize("depth,n_boards,fill", [(1, 6, 13), (2, 6, 13), (3, 3, 14)])
def test_batched_search_matches_reference_recursion(evaluator, depth, n_boards, fill):
    """Boards are filled hard at depth 3 because the reference walks the tree one leaf
    at a time; the tree shape it checks is the same at any occupancy."""
    rng = np.random.default_rng(depth)
    boards = random_boards(n_boards, rng, fill=fill)
    ctx = search.SearchContext(evaluator=evaluator, scale=SCALE, gamma=GAMMA,
                               stats=search.SearchStats(), dedup=False)
    values, legal = search.action_values(boards, depth, ctx)
    for i, board in enumerate(boards):
        expected = ref_action_values(board, depth, evaluator)
        for a in range(4):
            if np.isneginf(expected[a]):
                assert np.isneginf(values[i, a])
                assert not legal[i, a]
            else:
                assert legal[i, a]
                assert values[i, a] == pytest.approx(expected[a], abs=2e-4)


def test_depth_one_reproduces_the_stage_one_greedy_rule(net, evaluator):
    """The stage-1 policy is r / scale + gamma * V(afterstate); depth 1 must be that."""
    rng = np.random.default_rng(7)
    boards = random_boards(64, rng, fill=9)
    ctx = search.SearchContext(evaluator=evaluator, scale=SCALE, gamma=GAMMA,
                               stats=search.SearchStats(), dedup=False)
    values, legal = search.action_values(boards, 1, ctx)

    expected = np.full((64, 4), -np.inf, dtype=np.float32)
    for a in range(4):
        after, reward, changed = env.move(boards, a)
        with torch.no_grad():
            v = net(torch.from_numpy(after.reshape(-1, 16)).long()).numpy()
        q = reward.astype(np.float32) / np.float32(SCALE) + np.float32(GAMMA) * v
        expected[changed, a] = q[changed]

    np.testing.assert_allclose(np.where(legal, values, 0.0), np.where(legal, expected, 0.0),
                               rtol=0, atol=1e-5)
    assert (values.argmax(axis=1) == expected.argmax(axis=1)).all()


def test_dedup_does_not_change_the_chosen_moves(net):
    rng = np.random.default_rng(11)
    boards = random_boards(24, rng, fill=12)
    chosen = []
    for dedup in (False, True):
        stats = search.SearchStats()
        policy = search.make_learned_policy(net, 2, SCALE, GAMMA, torch.device("cpu"),
                                            chunk=128, dedup=dedup, stats=stats)
        chosen.append(policy(boards))
    np.testing.assert_array_equal(chosen[0], chosen[1])


def test_terminal_states_are_worth_zero_and_return_no_move(evaluator):
    dead = np.array([[1, 2, 1, 2], [2, 1, 2, 1], [1, 2, 1, 2], [2, 1, 2, 1]], dtype=np.int8)
    assert not env.legal_moves(dead[None]).any()
    ctx = search.SearchContext(evaluator=evaluator, scale=SCALE, gamma=GAMMA,
                               stats=search.SearchStats(), dedup=False)
    assert search.state_values(dead[None], 2, ctx)[0] == 0.0
    values, legal = search.action_values(dead[None], 2, ctx)
    assert not legal.any()
    actions = values.argmax(axis=1).astype(np.int64)
    actions[~legal.any(axis=1)] = -1
    assert actions[0] == -1


def test_spawn_children_weights_sum_to_one_per_afterstate():
    rng = np.random.default_rng(3)
    boards = random_boards(8, rng, fill=11)
    children, parent, prob = search.spawn_children(boards)
    totals = np.bincount(parent, weights=prob, minlength=8)
    np.testing.assert_allclose(totals, np.ones(8))
    assert children.shape[0] == parent.size == prob.size


def test_spawn_children_of_a_full_afterstate_is_itself():
    full = np.arange(1, 17, dtype=np.int8).reshape(4, 4)
    full[full > 15] = 15
    children, parent, prob = search.spawn_children(full[None])
    assert children.shape[0] == 1
    np.testing.assert_array_equal(children[0], full)
    assert prob[0] == 1.0


def test_pack_keys_is_injective_on_distinct_boards():
    rng = np.random.default_rng(5)
    boards = random_boards(500, rng, fill=8)
    keys = search.pack_keys(boards)
    flat = boards.reshape(500, 16)
    _, first = np.unique(keys, return_index=True)
    for i in first:
        same = np.nonzero(keys == keys[i])[0]
        for j in same:
            np.testing.assert_array_equal(flat[i], flat[j])


# ---------------------------------------------------------------------------
# The handcrafted arm must be the frozen baseline.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("depth,baseline", [(2, baselines.expectimax_d2),
                                            (3, baselines.expectimax_d3)])
def test_handcrafted_policy_matches_the_frozen_baseline(depth, baseline):
    rng = np.random.default_rng(depth + 100)
    boards = random_boards(24, rng, fill=12)
    policy = search.make_handcrafted_policy(depth)
    np.testing.assert_array_equal(policy(boards), baseline(boards))


def test_handcrafted_policy_returns_minus_one_when_no_move_is_legal():
    dead = np.array([[1, 2, 1, 2], [2, 1, 2, 1], [1, 2, 1, 2], [2, 1, 2, 1]], dtype=np.int8)
    assert search.make_handcrafted_policy(2)(dead[None])[0] == -1


# ---------------------------------------------------------------------------
# Node counters.
# ---------------------------------------------------------------------------

def _brute_force_handcrafted_leaves(bitboard, depth):
    """Leaf heuristic calls of the frozen search, counted by re-walking it independently."""

    def max_leaves(b, d):
        if d == 0:
            return 1
        total = 0
        found = False
        for a in range(4):
            nb, changed = heuristic.apply_move(b, a)
            if not changed:
                continue
            found = True
            total += expect_leaves(nb, d)
        return 1 if not found else total

    def expect_leaves(b, d):
        empties = [i for i in range(16) if (int(b) >> (4 * i)) & 0xF == 0]
        if not empties:
            return max_leaves(b, d - 1)
        return sum(max_leaves(np.uint64(int(b) | (v << (4 * c))), d - 1)
                   for c in empties for v in (1, 2))

    total = 0
    for a in range(4):
        nb, changed = heuristic.apply_move(bitboard, a)
        if changed:
            total += expect_leaves(nb, depth)
    return total


@pytest.mark.parametrize("depth", [1, 2])
def test_handcrafted_node_counter_matches_brute_force(depth):
    rng = np.random.default_rng(depth + 200)
    for board in random_boards(4, rng, fill=13):
        b = heuristic.board_to_bitboard(board)
        _, _, leaves = search.handcrafted_node_counts(b, depth)
        assert leaves == _brute_force_handcrafted_leaves(b, depth)


def test_learned_node_counter_matches_the_batched_search(net):
    """The counted leaf evaluations are what the batched search actually asks for."""
    rng = np.random.default_rng(17)
    boards = random_boards(5, rng, fill=13)
    counted = sum(search.learned_node_counts(heuristic.board_to_bitboard(b), 2)[2]
                  for b in boards)
    stats = search.SearchStats()
    policy = search.make_learned_policy(net, 2, SCALE, GAMMA, torch.device("cpu"),
                                        chunk=256, dedup=False, stats=stats)
    policy(boards)
    assert stats.leaf_boards_expanded == counted


def test_learned_node_counts_grow_with_depth():
    rng = np.random.default_rng(23)
    board = heuristic.board_to_bitboard(random_boards(1, rng, fill=13)[0])
    d1 = search.learned_node_counts(board, 1)
    d2 = search.learned_node_counts(board, 2)
    assert d1[1] == 0            # depth 1 expands no chance node
    assert d2[1] > 0
    assert d2[2] > d1[2]


def test_node_counts_over_boards_reports_means():
    rng = np.random.default_rng(29)
    boards = list(random_boards(3, rng, fill=13))
    out = search.node_counts_over_boards(boards, 1, "learned")
    assert out["boards"] == 3
    assert out["leaf_evaluations_per_move"] > 0


# ---------------------------------------------------------------------------
# The harness property the stage-2 script relies on when two arms run different
# numbers of games: a deterministic policy's per-game result depends only on the seed.
# ---------------------------------------------------------------------------

def test_evaluate_is_per_seed_reproducible_under_a_shorter_seed_set():
    short = evaluate.evaluate(baselines.greedy_merge, seeds=range(3000, 3010))
    long = evaluate.evaluate(baselines.greedy_merge, seeds=range(3000, 3030))
    assert short["scores"] == long["scores"][:10]
    assert short["max_tiles"] == long["max_tiles"][:10]


def test_learned_policy_plays_through_the_frozen_harness(net):
    policy = search.make_learned_policy(net, 1, SCALE, GAMMA, torch.device("cpu"),
                                        chunk=512, sample_every=1, max_samples=5)
    metrics = evaluate.evaluate(policy, seeds=range(3000, 3004))
    assert metrics["n_games"] == 4
    assert metrics["mean_score"] > 0
    assert policy.stats.decisions > 0
    assert policy.stats.leaf_evaluations > 0
    assert 0 < len(policy.stats.sampled_boards) <= 5


def test_agents_loader_and_search_agree_on_the_stage_one_rule(net, tmp_path, monkeypatch):
    """load_td_policy and depth-1 search choose the same move from the same network."""
    path = tmp_path / "ckpt.pt"
    torch.save({"model_state": net.state_dict(),
                "config": {"trunk": {"vocab_size": 16, "n_positions": 16, "d_model": 32,
                                     "n_layers": 2, "n_heads": 2, "mlp_hidden": 64},
                           "reward_scale": SCALE, "gamma": GAMMA},
                "algo": "td", "seed": 0, "env_steps": 0, "wall_time": 0.0}, path)
    stage1 = agents.load_td_policy(str(path), device=torch.device("cpu"))
    stage2 = search.make_learned_policy(net, 1, SCALE, GAMMA, torch.device("cpu"), chunk=256)
    rng = np.random.default_rng(31)
    boards = random_boards(128, rng, fill=9)
    np.testing.assert_array_equal(stage1(boards), stage2(boards))
