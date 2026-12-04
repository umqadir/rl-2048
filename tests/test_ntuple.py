"""Tests for the stage-2 n-tuple baseline: the packed-board kernels, the value function,
the learning rule, and the eval policy.

The n-tuple network is a second, independent implementation of 2048's move dynamics (a
64-bit packed board rather than the batched int8 arrays of rl2048.env), so the first thing
checked here is that it agrees with the environment the registered comparison was measured
on: afterstates, merge rewards and legality flags, over a large random board suite and all
four actions. Everything downstream would be comparing two different games otherwise.

The value function is checked against a slow reference that spells out the definition, and
against the property that makes symmetric sampling worth doing: sharing one table across a
pattern's eight orientations makes the value exactly invariant under the board symmetries,
which in turn makes the greedy policy exactly equivariant. Both are asserted, not assumed.

Most tests build a small custom pattern set so the weight tables fit in a few megabytes;
the conventional 6-cell sets are half a gigabyte and are only instantiated where the test
is about them.
"""

import numpy as np
import pytest

from rl2048 import env
from rl2048 import evaluate
from rl2048 import ntuple
from rl2048 import symmetry

# Small patterns, so a whole network is 2 * 16**3 = 8,192 weights.
TINY_PATTERNS = ((0, 1, 2), (4, 5, 6), (0, 4, 5))

SUITE = symmetry.random_boards(4000, seed=21)
SMALL = symmetry.random_boards(200, seed=22)


def tiny_network(seed=0, random_weights=True):
    net = ntuple.NTupleNetwork(pattern_set="tiny", patterns=TINY_PATTERNS)
    if random_weights:
        rng = np.random.Generator(np.random.PCG64(seed))
        net.weights[:] = rng.standard_normal(net.n_weights).astype(np.float32)
    return net


# ---------------------------------------------------------------------------
# Packed board against the environment the registered comparison used
# ---------------------------------------------------------------------------


def test_bitboard_packing_round_trip():
    packed = ntuple.boards_to_bitboards(SUITE)
    assert np.array_equal(ntuple.bitboards_to_boards(packed), SUITE)


@pytest.mark.parametrize("action", [0, 1, 2, 3])
def test_move_kernel_agrees_with_env(action):
    """The packed-board move reproduces env.move exactly: board, reward, changed flag."""
    reference_board, reference_reward, reference_changed = env.move(SUITE, action)
    packed = ntuple.boards_to_bitboards(SUITE)
    got_board = np.empty_like(packed)
    got_reward = np.empty(packed.size, dtype=np.int64)
    got_changed = np.empty(packed.size, dtype=bool)
    for i, b in enumerate(packed):
        nb, reward, changed = ntuple.move_bitboard(b, action)
        got_board[i] = nb
        got_reward[i] = reward
        got_changed[i] = changed
    assert np.array_equal(ntuple.bitboards_to_boards(got_board), reference_board)
    assert np.array_equal(got_reward, reference_reward)
    assert np.array_equal(got_changed, reference_changed)


def test_spawn_places_one_tile_of_the_right_kind():
    ntuple.seed_rng(5)
    counts = {1: 0, 2: 0}
    for _ in range(2000):
        board = ntuple.bitboards_to_boards(np.asarray([ntuple._new_game()]))[0]
        values = board[board > 0]
        assert values.size == 2
        for v in values:
            counts[int(v)] += 1
    total = counts[1] + counts[2]
    assert total == 4000
    # 0.9 / 0.1 split; the interval is wide enough that a correct spawn never trips it.
    assert 0.86 < counts[1] / total < 0.94


# ---------------------------------------------------------------------------
# Feature construction and the value function
# ---------------------------------------------------------------------------


def test_conventional_pattern_sets_are_well_formed():
    for name, patterns in ntuple.PATTERN_SETS.items():
        assert len(patterns) == int(name.split("x")[0]), name
        for pattern in patterns:
            assert len(pattern) == ntuple.TUPLE_SIZE == 6
            assert len(set(pattern)) == len(pattern)
            assert all(0 <= c < 16 for c in pattern)


def test_build_features_expands_over_the_group():
    cells, base = ntuple.build_features(TINY_PATTERNS)
    assert cells.shape == (len(TINY_PATTERNS) * 8, 3)
    assert base.shape == (len(TINY_PATTERNS) * 8,)
    # Eight consecutive features share one table, one table per pattern.
    for p in range(len(TINY_PATTERNS)):
        assert set(base[p * 8:(p + 1) * 8]) == {p * 16 ** 3}


def test_build_features_rejects_malformed_patterns():
    with pytest.raises(ValueError):
        ntuple.build_features(((0, 1, 1),))
    with pytest.raises(ValueError):
        ntuple.build_features(((0, 1, 16),))
    with pytest.raises(ValueError):
        ntuple.build_features(((0, 1, 2), (0, 1)))


def _slow_value(net, board):
    """The definition, spelled out: sum each pattern's entry on each transformed board."""
    total = 0.0
    for p, pattern in enumerate(net.patterns):
        for element in symmetry.D4_ELEMENTS:
            transformed = element.transform(board.reshape(1, 4, 4))[0].reshape(16)
            index = 0
            for k, cell in enumerate(pattern):
                index |= int(transformed[cell]) << (4 * k)
            total += float(net.weights[p * net.table_size + index])
    return total


def test_value_matches_the_slow_reference():
    net = tiny_network()
    fast = net.value(SMALL)
    slow = np.asarray([_slow_value(net, b) for b in SMALL])
    assert np.allclose(fast, slow, atol=1e-5)


@pytest.mark.parametrize("element", symmetry.D4_ELEMENTS, ids=lambda e: e.name)
def test_value_is_exactly_symmetry_invariant(element):
    """Sharing one table across a pattern's eight orientations makes V invariant under D4."""
    net = tiny_network()
    assert np.allclose(net.value(element.transform(SMALL)), net.value(SMALL), atol=1e-5)


def test_zero_initialized_network_values_everything_at_zero():
    net = ntuple.NTupleNetwork(pattern_set="tiny", patterns=TINY_PATTERNS)
    assert np.all(net.value(SMALL) == 0.0)


# ---------------------------------------------------------------------------
# The learning rule
# ---------------------------------------------------------------------------


def test_update_moves_the_value_by_alpha_times_the_error():
    """Each of the n_features entries takes alpha/n_features of the error, so V moves by
    alpha * error exactly, including when two features select the same entry."""
    net = tiny_network(seed=3)
    cells = np.empty(16, dtype=np.int64)
    board = SMALL[7]
    packed = ntuple.boards_to_bitboards(board.reshape(1, 4, 4))[0]
    before = net.value(board.reshape(1, 4, 4))[0]

    alpha, error = 0.25, 8.0
    ntuple._extract(packed, cells)
    ntuple._update_from_cells(net.weights, net.feature_cells, net.feature_base, cells,
                              alpha * error / net.n_features)
    after = net.value(board.reshape(1, 4, 4))[0]
    assert after - before == pytest.approx(alpha * error, rel=1e-4)


def test_training_learns_to_play_better_than_random():
    """A short run on the conventional 4x6 set must beat random play by a wide margin."""
    net = ntuple.NTupleNetwork("4x6")
    record = ntuple.train(net, 200_000, seed=0, chunk_steps=100_000, progress=False)
    assert record["env_steps"] == 200_000
    assert record["games"] > 0
    # Random play means about 1,100 (results/baselines.json); a trained n-tuple is far above.
    assert record["mean_score_recent_completed_games"] > 3000
    assert net.occupancy()["touched"] > 0


def test_training_is_deterministic_given_the_seed():
    a = ntuple.NTupleNetwork(pattern_set="tiny", patterns=TINY_PATTERNS)
    b = ntuple.NTupleNetwork(pattern_set="tiny", patterns=TINY_PATTERNS)
    ra = ntuple.train(a, 20_000, seed=4, chunk_steps=20_000, progress=False)
    rb = ntuple.train(b, 20_000, seed=4, chunk_steps=20_000, progress=False)
    assert ra["games"] == rb["games"]
    assert ra["best_training_score"] == rb["best_training_score"]
    assert np.array_equal(a.weights, b.weights)


def test_chunking_does_not_change_the_run():
    """A chunk boundary is a logging convenience; the algorithm must not see it."""
    one = ntuple.NTupleNetwork(pattern_set="tiny", patterns=TINY_PATTERNS)
    many = ntuple.NTupleNetwork(pattern_set="tiny", patterns=TINY_PATTERNS)
    ntuple.train(one, 40_000, seed=6, chunk_steps=40_000, progress=False)
    ntuple.train(many, 40_000, seed=6, chunk_steps=5_000, progress=False)
    assert np.array_equal(one.weights, many.weights)


# ---------------------------------------------------------------------------
# The eval policy: the interface the frozen harness expects
# ---------------------------------------------------------------------------


def _reachable_boards(n, seed):
    """Boards from real random play, which is what the policy meets during evaluation."""
    rng = np.random.Generator(np.random.PCG64(seed))
    boards = env.reset(n, rng)
    for _ in range(30):
        legal = env.legal_moves(boards)
        priority = rng.random(legal.shape)
        priority[~legal] = -1.0
        actions = priority.argmax(axis=1).astype(np.int64)
        actions[~legal.any(axis=1)] = -1
        boards, _, changed = env.apply_actions(boards, actions)
        boards = env.spawn_batch(boards, rng, mask=changed)
    return boards


def test_policy_returns_only_legal_actions():
    net = tiny_network(seed=8)
    boards = _reachable_boards(300, seed=9)
    legal = env.legal_moves(boards)
    actions = net.policy()(boards, None)
    alive = legal.any(axis=1)
    assert np.all(actions[~alive] == -1)
    assert np.all(legal[np.where(alive)[0], actions[alive]])


def test_policy_matches_a_slow_one_ply_reference():
    net = tiny_network(seed=10)
    boards = _reachable_boards(200, seed=11)
    actions = net.policy()(boards, None)
    for i, board in enumerate(boards):
        best, best_action = None, -1
        for a in range(4):
            after, reward, changed = env.move(board.reshape(1, 4, 4), a)
            if not changed[0]:
                continue
            total = float(reward[0]) + net.value(after)[0]
            if best is None or total > best:
                best, best_action = total, a
        assert actions[i] == best_action


@pytest.mark.parametrize("element", symmetry.D4_ELEMENTS, ids=lambda e: e.name)
def test_policy_is_equivariant_under_the_board_symmetries(element):
    """Invariant values plus equivariant rewards make the greedy choice equivariant."""
    net = tiny_network(seed=12)
    boards = _reachable_boards(200, seed=13)
    actions = net.policy()(boards, None)
    transformed = net.policy()(element.transform(boards), None)
    assert np.array_equal(transformed, symmetry.permute_actions(actions, element))


def test_policy_plays_through_the_frozen_harness():
    """The stage-2 seed set, through the harness the registered comparison used."""
    net = ntuple.NTupleNetwork("4x6")
    ntuple.train(net, 200_000, seed=0, chunk_steps=200_000, progress=False)
    metrics = evaluate.evaluate(net.policy(), seeds=range(3000, 3020))
    assert metrics["n_games"] == 20
    assert metrics["mean_score"] > 3000
    assert len(metrics["scores"]) == 20
    assert metrics["moves_max"] < evaluate.MAX_MOVES


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def test_save_and_load_round_trip(tmp_path):
    net = tiny_network(seed=14)
    path = str(tmp_path / "net.npz")
    net.save(path)
    loaded = ntuple.NTupleNetwork.load(path)
    assert loaded.patterns == net.patterns
    assert loaded.pattern_set == net.pattern_set
    assert np.array_equal(loaded.weights, net.weights)
    assert np.array_equal(loaded.value(SMALL), net.value(SMALL))


def test_weight_size_is_validated():
    with pytest.raises(ValueError):
        ntuple.NTupleNetwork(pattern_set="tiny", patterns=TINY_PATTERNS,
                             weights=np.zeros(5, dtype=np.float32))
    with pytest.raises(ValueError):
        ntuple.NTupleNetwork(pattern_set="nonexistent")
