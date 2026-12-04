"""Property tests for the vectorized 2048 environment.

The fast env (lookup tables) is checked against the slow reference implementation
across large random samples plus hand-picked cases, and the spawn distribution and
per-game determinism are checked directly.
"""

import numpy as np
import pytest

from rl2048 import env
from rl2048 import reference
from rl2048 import baselines


def _pack(row):
    return (row[0] << 12) | (row[1] << 8) | (row[2] << 4) | row[3]


def test_row_table_matches_reference_random():
    """Row move tables agree with the reference line move for many random rows."""
    rng = np.random.Generator(np.random.PCG64(1))
    rows = rng.integers(0, 16, size=(100000, 4), dtype=np.int64)
    for row in rows:
        packed = _pack(row)
        exp_line, exp_reward = reference.move_line_left(list(row))
        assert list(env._unpack_rows(np.array([[env.MOVED_TABLE[packed]]]))[0, 0]) == exp_line
        assert int(env.REWARD_TABLE[packed]) == exp_reward
        assert bool(env.CHANGED_TABLE[packed]) == (exp_line != list(row))


def test_row_table_covers_all_rows():
    """Every one of the 65536 packed rows agrees with the reference."""
    for packed in range(65536):
        row = [(packed >> 12) & 0xF, (packed >> 8) & 0xF, (packed >> 4) & 0xF, packed & 0xF]
        exp_line, exp_reward = reference.move_line_left(row)
        assert _pack(exp_line) == int(env.MOVED_TABLE[packed])
        assert int(env.REWARD_TABLE[packed]) == exp_reward
        assert bool(env.CHANGED_TABLE[packed]) == (exp_line != row)


@pytest.mark.parametrize(
    "row, expected, reward",
    [
        ([1, 1, 1, 1], [2, 2, 0, 0], 8),   # [2,2,2,2] -> [4,4,0,0]
        ([2, 1, 1, 0], [2, 2, 0, 0], 4),   # [4,2,2,0] -> [4,4,0,0]
        ([1, 0, 0, 1], [2, 0, 0, 0], 4),   # [2,0,0,2] -> [4,0,0,0]
        ([2, 2, 2, 0], [3, 2, 0, 0], 8),   # no double merge: [4,4,4,0] -> [8,4,0,0]
    ],
)
def test_row_hand_cases(row, expected, reward):
    packed = _pack(row)
    assert _pack(expected) == int(env.MOVED_TABLE[packed])
    assert int(env.REWARD_TABLE[packed]) == reward


def test_non_mergeable_full_row_is_unchanged():
    """A full row of distinct tiles cannot move left: illegal."""
    row = [1, 2, 3, 4]
    packed = _pack(row)
    assert bool(env.CHANGED_TABLE[packed]) is False
    assert int(env.REWARD_TABLE[packed]) == 0


def test_lockstep_random_play_matches_reference():
    """200k board-steps of random play: fast env and reference stay identical.

    Boards start identical; each step chooses a uniformly random legal action per
    game, both implementations apply it, and the same spawn (cell and value) is
    injected into both. Afterstates, rewards, legality masks, and done flags are
    asserted equal at every step. Terminal games are reset in lockstep.
    """
    n_boards = 100
    target_steps = 200000
    rng = np.random.Generator(np.random.PCG64(7))

    def fresh():
        board = np.zeros((4, 4), dtype=np.int8)
        for _ in range(2):
            empties = np.where(board.reshape(16) == 0)[0]
            cell = empties[rng.integers(empties.size)]
            board.reshape(16)[cell] = 1 if rng.random() < 0.9 else 2
        return board

    boards = np.stack([fresh() for _ in range(n_boards)])

    steps = 0
    while steps < target_steps:
        vec_legal = env.legal_moves(boards)
        for i in range(n_boards):
            ref_legal = reference.legal_moves(boards[i].tolist())
            assert list(vec_legal[i]) == ref_legal

            legal_actions = np.where(vec_legal[i])[0]
            if legal_actions.size == 0:
                boards[i] = fresh()
                continue

            action = int(legal_actions[rng.integers(legal_actions.size)])

            vec_new, vec_reward, vec_changed = env.move(boards[i][None], action)
            ref_new, ref_reward, ref_changed = reference.move(boards[i].tolist(), action)
            assert vec_new[0].tolist() == ref_new
            assert int(vec_reward[0]) == ref_reward
            assert bool(vec_changed[0]) == ref_changed

            board = vec_new[0].copy()
            empties = np.where(board.reshape(16) == 0)[0]
            cell = empties[rng.integers(empties.size)]
            value = 1 if rng.random() < 0.9 else 2
            board.reshape(16)[cell] = value
            boards[i] = board

            vec_done = not env.legal_moves(board[None]).any()
            ref_done = not any(reference.legal_moves(board.tolist()))
            assert vec_done == ref_done
            if vec_done:
                boards[i] = fresh()

            steps += 1
            if steps >= target_steps:
                break


def test_spawn_value_distribution():
    """Spawned tiles are ~90% value 2 (exp 1) and ~10% value 4 (exp 2)."""
    rng = np.random.Generator(np.random.PCG64(3))
    board = np.zeros((1, 4, 4), dtype=np.int8)
    twos = 0
    fours = 0
    trials = 200000
    for _ in range(trials):
        out = env.spawn_batch(board, rng)
        v = out.reshape(16).max()
        if v == 1:
            twos += 1
        elif v == 2:
            fours += 1
    frac4 = fours / (twos + fours)
    assert abs(frac4 - 0.1) < 0.01


def test_spawn_is_uniform_over_empties():
    """Spawn cell is uniform over empty cells (loose chi-square-style bound)."""
    rng = np.random.Generator(np.random.PCG64(5))
    # One board with cells 0..3 of the top row filled, 12 empties elsewhere.
    base = np.zeros((1, 4, 4), dtype=np.int8)
    base[0, 0, :] = 5
    empties = np.where(base.reshape(16) == 0)[0]
    counts = np.zeros(16)
    trials = 120000
    for _ in range(trials):
        out = env.spawn_batch(base, rng)
        diff = np.where((out - base).reshape(16) != 0)[0]
        counts[diff[0]] += 1
    expected = trials / empties.size
    for e in empties:
        assert abs(counts[e] - expected) < 0.15 * expected
    # Filled cells never receive a spawn.
    for f in np.where(base.reshape(16) != 0)[0]:
        assert counts[f] == 0


def test_eval_determinism_same_seed():
    """Same eval seed and fixed policy reproduce an identical full game."""

    def play(seed):
        board, rng = env.reset_eval(seed)
        score = 0
        trace = [board.copy()]
        while True:
            action = int(baselines.greedy_merge(board[None])[0])
            if action < 0:
                break
            new, reward, changed = env.move(board[None], action)
            if not changed[0]:
                break
            board = env.spawn_single(new[0], rng)
            score += int(reward[0])
            trace.append(board.copy())
        return score, trace

    score_a, trace_a = play(123)
    score_b, trace_b = play(123)
    assert score_a == score_b
    assert len(trace_a) == len(trace_b)
    assert all(np.array_equal(x, y) for x, y in zip(trace_a, trace_b))

    # A different seed produces a different opening (sanity that the seed matters).
    _, trace_c = play(124)
    assert not np.array_equal(trace_a[0], trace_c[0])
