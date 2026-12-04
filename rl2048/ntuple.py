"""N-tuple afterstate value network for 2048, trained by temporal difference learning.

Stage 2, post-registration. Nothing here touches the frozen stage-1 comparison: this module
adds the baseline architecture that stage 1 lacked, so that the transformer's score can be
read against the standard approach for this game rather than against scripted search alone.

What an n-tuple network is
--------------------------
The board is read through a small number of fixed cell patterns. A pattern of six cells,
each holding a tile exponent in 0..15, has 16**6 = 16,777,216 possible configurations, so
its value contribution can be stored as a plain lookup table indexed by the packed
configuration. The value of a board is the sum of the table entries the patterns select.
There is no hidden layer and no arithmetic beyond the summation; the capacity lives
entirely in the table size. This is the architecture the 2048 literature settled on
(Szubert and Jaskowski 2014, "Temporal Difference Learning of N-tuple Networks for the
Game 2048"), and it is what a reader needs in order to judge whether a transformer trunk
was a reasonable choice for the same job.

Patterns
--------
Two conventional pattern sets are provided, written in the standard notation where the
sixteen board cells are numbered row-major from the top left:

    0  1  2  3
    4  5  6  7
    8  9 10 11
   12 13 14 15

  4x6  012345 456789 012456 45689a   (Yeh et al.)
  8x6  012456 456789 012345 234569 01259a 345678 134567 01489a   (Matsuzaki)

Both are the sets carried as `4x6patt` and `8x6patt` by TDL2048+, the reference n-tuple
implementation for this game.

Symmetric sampling
------------------
2048 is invariant under the eight symmetries of the square, so every pattern is evaluated
on all eight orientations of the board against one shared table. A pattern therefore
contributes eight table lookups, and the resulting value function is exactly invariant
under the group by construction, which the tests check. Weight sharing across the orbit is
both the standard practice and an eight-fold increase in the number of training examples
each table entry receives.

Learning
--------
Afterstate TD(0), the same learning rule as `rl2048/td.py` and with the same afterstate
formulation: from state s the deterministic move dynamics give afterstate s'_a and merge
reward r_a for each legal action a, the policy takes the argmax of r_a + V(s'_a), and the
previous afterstate is moved toward the reward and value of the next one,

    V(s'_m) <- V(s'_m) + alpha * (r_(m+1) + V(s'_(m+1)) - V(s'_m)),

with a target of exactly 0 for the last afterstate of a game. Two deliberate differences
from the transformer run, both of which are the standard choice for this architecture and
are stated wherever the comparison is reported. Rewards are raw game score, not divided by
128, because a lookup table has no reason to prefer a normalized target. And action
selection during training is greedy with no epsilon-greedy exploration, because the spawn
distribution supplies the stochasticity and the n-tuple literature trains greedily.

alpha is the step size on the value, not on an individual weight: a value is the sum of
n_features table entries, so each entry receives alpha / n_features of the TD error and the
value moves by alpha times the error.

Speed
-----
Training is a single game played sequentially, which is the standard regime for this
method and is fast enough on CPU because a value is a handful of table lookups. The inner
loop is numba-compiled over a 64-bit packed board using the same packing as
`rl2048/heuristic.py`: cell (r, c) occupies the nibble at bit 16*r + 4*(3-c), so
`rl2048.env`'s row tables apply unchanged.
"""

import json
import os
import time
from collections import deque

import numpy as np
from numba import njit

from . import symmetry
from .env import MOVED_TABLE, REWARD_TABLE
from .heuristic import _rev, _transpose

# Cell configurations a 6-cell pattern can take: 16 exponents per cell. Every pattern in the
# conventional sets below holds six cells; the code is written for any common tuple size so
# that the tests can exercise it on tables small enough to hold several of.
TUPLE_SIZE = 6
TABLE_SIZE = 16 ** TUPLE_SIZE

# Conventional pattern sets, in the standard row-major cell numbering (see module docstring).
PATTERN_SETS = {
    "4x6": (
        (0, 1, 2, 3, 4, 5),
        (4, 5, 6, 7, 8, 9),
        (0, 1, 2, 4, 5, 6),
        (4, 5, 6, 8, 9, 10),
    ),
    "8x6": (
        (0, 1, 2, 4, 5, 6),
        (4, 5, 6, 7, 8, 9),
        (0, 1, 2, 3, 4, 5),
        (2, 3, 4, 5, 6, 9),
        (0, 1, 2, 5, 9, 10),
        (3, 4, 5, 6, 7, 8),
        (1, 3, 4, 5, 6, 7),
        (0, 1, 4, 8, 9, 10),
    ),
}

DEFAULT_PATTERN_SET = "8x6"

# Bit shift of each row-major cell index under the packed-board convention of
# rl2048/heuristic.py: cell (r, c) sits at 16*r + 4*(3-c).
CELL_SHIFT = np.asarray([16 * (i // 4) + 4 * (3 - i % 4) for i in range(16)], dtype=np.uint64)


def build_features(patterns):
    """Expand a pattern set over the eight board symmetries.

    Returns (feature_cells, feature_base). feature_cells is (n_features, TUPLE_SIZE) holding
    the row-major cell indices each feature reads, and feature_base is (n_features,) holding
    the offset of that feature's table inside the flat weight vector. Features derived from
    the same pattern share a table, which is what makes the value function invariant under
    the group.

    A feature for pattern p under group element g reads pattern p's cells from g(board).
    Cell q of g(board) holds board's cell `cell_source[q]`, so the feature reads the original
    board at cell_source[pattern[k]].
    """
    patterns = tuple(tuple(int(c) for c in pattern) for pattern in patterns)
    if not patterns:
        raise ValueError("a pattern set needs at least one pattern")
    size = len(patterns[0])
    cells = []
    base = []
    for p, pattern in enumerate(patterns):
        if len(pattern) != size:
            raise ValueError("all patterns in a set must hold the same number of cells")
        if len(set(pattern)) != size:
            raise ValueError(f"pattern {pattern} repeats a cell")
        if not all(0 <= c < 16 for c in pattern):
            raise ValueError(f"pattern {pattern} has a cell outside 0..15")
        for element in symmetry.D4_ELEMENTS:
            cells.append([int(element.cell_source[c]) for c in pattern])
            base.append(p * 16 ** size)
    return np.asarray(cells, dtype=np.int64), np.asarray(base, dtype=np.int64)


# ---------------------------------------------------------------------------
# Packed-board kernels. The packing matches rl2048/heuristic.py exactly, so the
# row tables in rl2048/env.py apply without translation.
# ---------------------------------------------------------------------------


@njit(cache=True)
def _move_left_bb(b):
    """Slide and merge every row left on a packed board. Returns (board, reward, changed)."""
    new = np.uint64(0)
    reward = 0
    changed = False
    for r in range(4):
        row = (b >> np.uint64(16 * r)) & np.uint64(0xFFFF)
        nr = np.uint64(MOVED_TABLE[row])
        reward += REWARD_TABLE[row]
        if nr != row:
            changed = True
        new |= nr << np.uint64(16 * r)
    return new, reward, changed


@njit(cache=True)
def _move_right_bb(b):
    """Slide and merge every row right. Reversing a row turns the right move into a left one."""
    new = np.uint64(0)
    reward = 0
    changed = False
    for r in range(4):
        row = (b >> np.uint64(16 * r)) & np.uint64(0xFFFF)
        rev = _rev(row)
        nr = _rev(np.uint64(MOVED_TABLE[rev]))
        reward += REWARD_TABLE[rev]
        if nr != row:
            changed = True
        new |= nr << np.uint64(16 * r)
    return new, reward, changed


@njit(cache=True)
def move_bitboard(b, action):
    """The afterstate of a move on a packed board: (board, merge reward, changed).

    Actions are the env's: 0 up, 1 down, 2 left, 3 right. Vertical moves are the horizontal
    ones on the transposed board.
    """
    if action == 0:
        t = _transpose(b)
        nt, reward, changed = _move_left_bb(t)
        return _transpose(nt), reward, changed
    elif action == 1:
        t = _transpose(b)
        nt, reward, changed = _move_right_bb(t)
        return _transpose(nt), reward, changed
    elif action == 2:
        return _move_left_bb(b)
    else:
        return _move_right_bb(b)


@njit(cache=True)
def _extract(b, cells):
    """Write the sixteen tile exponents of a packed board into a length-16 buffer."""
    for i in range(16):
        cells[i] = np.int64((b >> CELL_SHIFT[i]) & np.uint64(0xF))


@njit(cache=True)
def _value_from_cells(weights, feature_cells, feature_base, cells):
    """Sum the table entry every feature selects."""
    total = 0.0
    for f in range(feature_cells.shape[0]):
        index = 0
        for k in range(feature_cells.shape[1]):
            index |= cells[feature_cells[f, k]] << (4 * k)
        total += weights[feature_base[f] + index]
    return total


@njit(cache=True)
def _update_from_cells(weights, feature_cells, feature_base, cells, step):
    """Add `step` to every table entry the features select."""
    for f in range(feature_cells.shape[0]):
        index = 0
        for k in range(feature_cells.shape[1]):
            index |= cells[feature_cells[f, k]] << (4 * k)
        weights[feature_base[f] + index] += step


@njit(cache=True)
def value_bitboard(weights, feature_cells, feature_base, b, cells):
    """V(board) for a packed board, using a caller-supplied length-16 scratch buffer."""
    _extract(b, cells)
    return _value_from_cells(weights, feature_cells, feature_base, cells)


@njit(cache=True)
def _spawn(b):
    """Place one tile on a uniformly random empty cell: exponent 1 at 0.9, else 2."""
    empties = 0
    for i in range(16):
        if (b >> np.uint64(4 * i)) & np.uint64(0xF) == np.uint64(0):
            empties += 1
    if empties == 0:
        return b
    pick = np.int64(np.random.random() * empties)
    exponent = np.uint64(1) if np.random.random() < 0.9 else np.uint64(2)
    seen = 0
    for i in range(16):
        if (b >> np.uint64(4 * i)) & np.uint64(0xF) == np.uint64(0):
            if seen == pick:
                return b | (exponent << np.uint64(4 * i))
            seen += 1
    return b


@njit(cache=True)
def _new_game():
    return _spawn(_spawn(np.uint64(0)))


@njit(cache=True)
def seed_rng(seed):
    """Seed numba's internal generator, which is what the training loop draws spawns from."""
    np.random.seed(seed)


@njit(cache=True)
def _greedy(weights, feature_cells, feature_base, b, cells):
    """Best action by r + V(afterstate). Returns (action, afterstate, reward, action value).

    Action -1 means no legal move. Ties keep the lowest action index, matching the argmax
    convention the stage-1 policies use.
    """
    best_action = -1
    best_board = np.uint64(0)
    best_reward = 0
    best_value = -1.0e30
    for a in range(4):
        nb, reward, changed = move_bitboard(b, a)
        if not changed:
            continue
        after_value = value_bitboard(weights, feature_cells, feature_base, nb, cells)
        total = reward + after_value
        if total > best_value:
            best_value = total
            best_action = a
            best_board = nb
            best_reward = reward
    return best_action, best_board, best_reward, best_value


@njit(cache=True)
def train_chunk(weights, feature_cells, feature_base, n_steps, alpha,
                board_state, game_state, out_scores, out_lengths, out_stats):
    """Run afterstate TD(0) for n_steps environment steps, resuming from the given state.

    board_state is uint64[2] holding (current board, previous afterstate); game_state is
    int64[3] holding (has previous afterstate, score so far, moves so far). Both are updated
    in place so the caller can log between chunks without restarting a game. Completed games
    are appended to out_scores and out_lengths, and the count is returned. out_stats receives
    (mean squared TD error, mean afterstate value, games completed).

    One environment step is one move, matching the budget currency of the stage-1 runs.
    """
    cells = np.empty(16, dtype=np.int64)
    step_scale = alpha / feature_cells.shape[0]

    board = board_state[0]
    previous = board_state[1]
    has_previous = game_state[0] != 0
    score = game_state[1]
    length = game_state[2]

    games = 0
    error_sq_sum = 0.0
    value_sum = 0.0
    steps = 0
    while steps < n_steps:
        action, after, reward, action_value = _greedy(
            weights, feature_cells, feature_base, board, cells)

        if action < 0:
            # The spawn that produced this board ended the game, so the afterstate before it
            # is the last of the game and its target is exactly zero.
            if has_previous:
                predicted = value_bitboard(weights, feature_cells, feature_base, previous, cells)
                error = -predicted
                error_sq_sum += error * error
                _extract(previous, cells)
                _update_from_cells(weights, feature_cells, feature_base, cells, step_scale * error)
            if games < out_scores.shape[0]:
                out_scores[games] = score
                out_lengths[games] = length
            games += 1
            board = _new_game()
            has_previous = False
            score = 0
            length = 0
            continue

        after_value = action_value - reward
        value_sum += after_value
        if has_previous:
            predicted = value_bitboard(weights, feature_cells, feature_base, previous, cells)
            error = action_value - predicted
            error_sq_sum += error * error
            _extract(previous, cells)
            _update_from_cells(weights, feature_cells, feature_base, cells, step_scale * error)

        previous = after
        has_previous = True
        score += reward
        length += 1
        board = _spawn(after)
        steps += 1

    board_state[0] = board
    board_state[1] = previous
    game_state[0] = 1 if has_previous else 0
    game_state[1] = score
    game_state[2] = length
    out_stats[0] = error_sq_sum / n_steps
    out_stats[1] = value_sum / n_steps
    out_stats[2] = games
    return games


@njit(cache=True)
def greedy_actions(weights, feature_cells, feature_base, bitboards, out_actions):
    """Fill out_actions with the greedy one-ply action for every packed board, -1 if dead."""
    cells = np.empty(16, dtype=np.int64)
    for i in range(bitboards.shape[0]):
        action, _, _, _ = _greedy(weights, feature_cells, feature_base, bitboards[i], cells)
        out_actions[i] = action


def boards_to_bitboards(boards):
    """(B, 4, 4) int8 exponent boards -> (B,) uint64 packed boards."""
    flat = boards.reshape(boards.shape[0], 16).astype(np.uint64)
    packed = np.zeros(boards.shape[0], dtype=np.uint64)
    for i in range(16):
        packed |= flat[:, i] << CELL_SHIFT[i]
    return packed


def bitboards_to_boards(bitboards):
    """(B,) uint64 packed boards -> (B, 4, 4) int8 exponent boards."""
    bitboards = np.asarray(bitboards, dtype=np.uint64)
    flat = np.empty((bitboards.shape[0], 16), dtype=np.int8)
    for i in range(16):
        flat[:, i] = ((bitboards >> CELL_SHIFT[i]) & np.uint64(0xF)).astype(np.int8)
    return flat.reshape(-1, 4, 4)


class NTupleNetwork:
    """An n-tuple afterstate value function: a pattern set and its weight tables.

    Weights are one flat float32 vector holding each pattern's table back to back, which
    keeps the hot path to a single-dimensional gather.
    """

    def __init__(self, pattern_set=DEFAULT_PATTERN_SET, weights=None, patterns=None):
        """pattern_set names one of PATTERN_SETS; patterns overrides it with explicit cells."""
        if patterns is None:
            if pattern_set not in PATTERN_SETS:
                raise ValueError(f"unknown pattern set {pattern_set!r}; "
                                 f"known: {sorted(PATTERN_SETS)}")
            patterns = PATTERN_SETS[pattern_set]
        self.pattern_set = pattern_set
        self.patterns = tuple(tuple(int(c) for c in pattern) for pattern in patterns)
        self.feature_cells, self.feature_base = build_features(self.patterns)
        self.tuple_size = len(self.patterns[0])
        self.table_size = 16 ** self.tuple_size
        size = len(self.patterns) * self.table_size
        if weights is None:
            weights = np.zeros(size, dtype=np.float32)
        weights = np.asarray(weights, dtype=np.float32).reshape(-1)
        if weights.size != size:
            raise ValueError(f"weights hold {weights.size} entries, expected {size}")
        self.weights = weights

    @property
    def n_features(self):
        """Table lookups per value: patterns times the eight board orientations."""
        return int(self.feature_cells.shape[0])

    @property
    def n_weights(self):
        return int(self.weights.size)

    def value(self, boards):
        """V for a batch of (B, 4, 4) int8 boards, as a (B,) float64 array."""
        boards = np.asarray(boards, dtype=np.int8).reshape(-1, 4, 4)
        packed = boards_to_bitboards(boards)
        out = np.empty(packed.shape[0], dtype=np.float64)
        _value_batch(self.weights, self.feature_cells, self.feature_base, packed, out)
        return out

    def policy(self):
        """The deterministic eval policy: f(boards, rng) -> actions, -1 when no move is legal.

        The signature and the conventions are the ones the frozen harness and the stage-1
        baselines use, so this policy plays through `rl2048.evaluate.evaluate` unchanged.
        """
        weights = self.weights
        feature_cells = self.feature_cells
        feature_base = self.feature_base

        def policy(boards, rng=None):
            boards = np.ascontiguousarray(boards, dtype=np.int8)
            packed = boards_to_bitboards(boards)
            actions = np.empty(packed.shape[0], dtype=np.int64)
            greedy_actions(weights, feature_cells, feature_base, packed, actions)
            return actions

        return policy

    def save(self, path):
        """Write weights and the pattern definition. The .npz keeps weights out of git."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez(path, weights=self.weights,
                 patterns=np.asarray(self.patterns, dtype=np.int64),
                 pattern_set=np.asarray(self.pattern_set))
        return path

    @classmethod
    def load(cls, path):
        """Rebuild from a saved file. The stored cell patterns are what the weights mean."""
        with np.load(path, allow_pickle=False) as data:
            return cls(pattern_set=str(data["pattern_set"]),
                       patterns=data["patterns"],
                       weights=data["weights"])

    def occupancy(self):
        """Fraction of table entries training has moved off zero, per pattern and overall."""
        per_pattern = self.weights.reshape(len(self.patterns), self.table_size)
        touched = (per_pattern != 0).sum(axis=1)
        return {
            "per_pattern": [int(t) for t in touched],
            "touched": int(touched.sum()),
            "total": int(self.weights.size),
            "fraction": float(touched.sum() / self.weights.size),
        }


@njit(cache=True)
def _value_batch(weights, feature_cells, feature_base, bitboards, out):
    cells = np.empty(16, dtype=np.int64)
    for i in range(bitboards.shape[0]):
        out[i] = value_bitboard(weights, feature_cells, feature_base, bitboards[i], cells)


def train(network, total_env_steps, log_path=None, seed=0, alpha=0.1,
          chunk_steps=1_000_000, checkpoint_path=None, checkpoint_every=None,
          progress=True):
    """Train an NTupleNetwork by afterstate TD(0) and return a run record.

    Training advances in chunks so that a JSONL line can be written between them without
    interrupting the game in progress; the chunk boundary is invisible to the algorithm.
    Log fields match `rl2048/td.py` where the quantity exists for both (env_steps,
    wall_time, mean_score_recent_completed_games, mean_episode_length, value_mean), plus the
    mean squared TD error under the name td_loss so a curve reads the same way.
    """
    board_state = np.zeros(2, dtype=np.uint64)
    game_state = np.zeros(3, dtype=np.int64)
    stats = np.zeros(3, dtype=np.float64)

    seed_rng(seed)
    board_state[0] = _new_game()

    # A chunk cannot finish more games than it has steps, and games run far longer than one
    # move; the bound is generous rather than tight, and the kernel counts games it cannot
    # store rather than writing past the end.
    capacity = max(1024, chunk_steps // 8)
    out_scores = np.zeros(capacity, dtype=np.int64)
    out_lengths = np.zeros(capacity, dtype=np.int64)

    recent_scores = deque(maxlen=200)
    recent_lengths = deque(maxlen=200)

    log_file = None
    if log_path:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        log_file = open(log_path, "a")

    env_steps = 0
    games_total = 0
    best_score = 0
    next_checkpoint = checkpoint_every
    start = time.perf_counter()
    while env_steps < total_env_steps:
        steps = int(min(chunk_steps, total_env_steps - env_steps))
        chunk_start = time.perf_counter()
        games = train_chunk(network.weights, network.feature_cells, network.feature_base,
                            steps, alpha, board_state, game_state,
                            out_scores, out_lengths, stats)
        env_steps += steps
        games_total += games
        for i in range(min(games, capacity)):
            recent_scores.append(int(out_scores[i]))
            recent_lengths.append(int(out_lengths[i]))
            best_score = max(best_score, int(out_scores[i]))

        wall = time.perf_counter() - start
        record = {
            "env_steps": env_steps,
            "wall_time": wall,
            "mean_score_recent_completed_games":
                float(np.mean(recent_scores)) if recent_scores else None,
            "mean_episode_length":
                float(np.mean(recent_lengths)) if recent_lengths else None,
            "td_loss": float(stats[0]),
            "value_mean": float(stats[1]),
            "games_completed": games_total,
            "best_score": best_score,
            "alpha": alpha,
        }
        if log_file:
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()
        if progress:
            rate = steps / max(time.perf_counter() - chunk_start, 1e-9)
            score = record["mean_score_recent_completed_games"]
            score_text = "n/a" if score is None else f"{score:.0f}"
            print(f"ntuple seed {seed} steps {env_steps:>11,} | {rate:>8.0f} env-steps/s | "
                  f"score {score_text} | best {best_score} | V {stats[1]:.0f}", flush=True)

        if checkpoint_path and next_checkpoint is not None and env_steps >= next_checkpoint:
            network.save(checkpoint_path)
            next_checkpoint += checkpoint_every

    if log_file:
        log_file.close()
    return {
        "env_steps": env_steps,
        "games": games_total,
        "wall_seconds": time.perf_counter() - start,
        "best_training_score": best_score,
        "mean_score_recent_completed_games":
            float(np.mean(recent_scores)) if recent_scores else None,
    }
