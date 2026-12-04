"""Fixed-weight board heuristic and expectimax search for the 2048 baselines.

The search runs on a 64-bit packed board (16 nibbles) with numba njit functions,
which keeps a full game's worth of decisions fast enough to evaluate depth 3 over
1000 games on a laptop. The packing matches env.py: cell (r, c) sits in the nibble
at bit shift 16*r + 4*(3-c), so a board's row r is (board >> 16*r) & 0xFFFF with
column 0 in the high nibble, and the env's MOVED_TABLE applies unchanged.

Heuristic
---------
The board evaluation follows the classic 2048 expectimax heuristic family (Ovolve's
2014 StackOverflow answer, https://stackoverflow.com/a/22498940, and nneonneo's
2048-ai C implementation, https://github.com/nneonneo/2048-ai). It is a weighted
sum of four terms computed in exponent (log) space:

  + empty-cell count
  - monotonicity penalty (rows and columns should be ordered)
  - smoothness penalty (adjacent tiles should be close in value)
  + a bonus when the largest tile sits in a corner

The weights below are frozen. They were chosen before any learned-agent evaluation
and are never retuned; this is the fixed reference heuristic named in the
pre-registration.

Search
------
Expectimax with the standard 2048 structure: max nodes over the four moves, chance
nodes over the spawn (each empty cell equally likely, tile 2 with probability 0.9
and tile 4 with probability 0.1). Depth d means d lookahead moves. The full chance
expansion is used at every depth; no truncation is applied (depth 3 over 1000 games
benchmarks well within the time budget on this machine).
"""

import numpy as np
from numba import njit

from .env import MOVED_TABLE

# Frozen heuristic weights (see module docstring).
W_EMPTY = 2.7
W_MONOTONICITY = 1.0
W_SMOOTHNESS = 0.1
W_CORNER = 0.5

# Nibble indices of the four board corners under this packing.
_CORNER_NIBBLES = (0, 3, 12, 15)


def _build_line_heuristic():
    """Per-line monotonicity and smoothness penalty for all 65536 packed rows.

    Returned as a positive penalty; the heuristic subtracts it for rows and
    columns alike, so one table serves both.
    """
    table = np.zeros(65536, dtype=np.float64)
    for packed in range(65536):
        exps = [(packed >> 12) & 0xF, (packed >> 8) & 0xF, (packed >> 4) & 0xF, packed & 0xF]
        incr = 0
        decr = 0
        smooth = 0
        for i in range(3):
            a, b = exps[i], exps[i + 1]
            if a > b:
                decr += a - b
            else:
                incr += b - a
            if a != 0 and b != 0:
                smooth += abs(a - b)
        mono = min(incr, decr)
        table[packed] = W_MONOTONICITY * mono + W_SMOOTHNESS * smooth
    return table


LINE_HEUR = _build_line_heuristic()


@njit
def _rev(x):
    """Reverse the four nibbles of a 16-bit row."""
    return (
        ((x & np.uint64(0xF)) << np.uint64(12))
        | ((x & np.uint64(0xF0)) << np.uint64(4))
        | ((x & np.uint64(0xF00)) >> np.uint64(4))
        | ((x & np.uint64(0xF000)) >> np.uint64(12))
    )


@njit
def _transpose(b):
    """Transpose the 4x4 nibble board."""
    t = np.uint64(0)
    for r in range(4):
        for c in range(4):
            nib = (b >> np.uint64(16 * r + 4 * (3 - c))) & np.uint64(0xF)
            t |= nib << np.uint64(16 * c + 4 * (3 - r))
    return t


@njit
def _move_left(b):
    new = np.uint64(0)
    changed = False
    for r in range(4):
        row = (b >> np.uint64(16 * r)) & np.uint64(0xFFFF)
        nr = np.uint64(MOVED_TABLE[row])
        if nr != row:
            changed = True
        new |= nr << np.uint64(16 * r)
    return new, changed


@njit
def _move_right(b):
    new = np.uint64(0)
    changed = False
    for r in range(4):
        row = (b >> np.uint64(16 * r)) & np.uint64(0xFFFF)
        nr = _rev(np.uint64(MOVED_TABLE[_rev(row)]))
        if nr != row:
            changed = True
        new |= nr << np.uint64(16 * r)
    return new, changed


@njit
def apply_move(b, action):
    """Move without spawning on a bitboard. Returns (new_board, changed)."""
    if action == 0:
        t = _transpose(b)
        nt, changed = _move_left(t)
        return _transpose(nt), changed
    elif action == 1:
        t = _transpose(b)
        nt, changed = _move_right(t)
        return _transpose(nt), changed
    elif action == 2:
        return _move_left(b)
    else:
        return _move_right(b)


@njit
def heuristic(b):
    empty = 0
    maxexp = np.uint64(0)
    for i in range(16):
        v = (b >> np.uint64(4 * i)) & np.uint64(0xF)
        if v == 0:
            empty += 1
        if v > maxexp:
            maxexp = v
    penalty = 0.0
    tb = _transpose(b)
    for r in range(4):
        penalty += LINE_HEUR[(b >> np.uint64(16 * r)) & np.uint64(0xFFFF)]
        penalty += LINE_HEUR[(tb >> np.uint64(16 * r)) & np.uint64(0xFFFF)]
    corner = 0.0
    if maxexp > 0:
        for i in _CORNER_NIBBLES:
            if (b >> np.uint64(4 * i)) & np.uint64(0xF) == maxexp:
                corner = W_CORNER * np.float64(maxexp)
                break
    return W_EMPTY * empty - penalty + corner


@njit
def _expect_value(b, depth):
    """Chance node: average heuristic value over the spawned tile."""
    total = 0.0
    empties = 0
    for i in range(16):
        if (b >> np.uint64(4 * i)) & np.uint64(0xF) == 0:
            empties += 1
            spawn2 = b | (np.uint64(1) << np.uint64(4 * i))
            spawn4 = b | (np.uint64(2) << np.uint64(4 * i))
            total += 0.9 * _max_value(spawn2, depth - 1)
            total += 0.1 * _max_value(spawn4, depth - 1)
    if empties == 0:
        return _max_value(b, depth - 1)
    return total / empties


@njit
def _max_value(b, depth):
    """Max node: best expected value over the legal moves."""
    if depth == 0:
        return heuristic(b)
    best = -1e18
    found = False
    for a in range(4):
        nb, changed = apply_move(b, a)
        if not changed:
            continue
        found = True
        v = _expect_value(nb, depth)
        if v > best:
            best = v
    if not found:
        return heuristic(b)
    return best


@njit
def choose_action(b, depth):
    """Return the expectimax-best action for a bitboard, or -1 if no move is legal."""
    best = -1e18
    best_a = -1
    for a in range(4):
        nb, changed = apply_move(b, a)
        if not changed:
            continue
        v = _expect_value(nb, depth)
        if v > best:
            best = v
            best_a = a
    return best_a


def board_to_bitboard(board):
    """(4, 4) int8 exponent board -> uint64 packed bitboard."""
    b = 0
    for r in range(4):
        for c in range(4):
            b |= int(board[r, c]) << (16 * r + 4 * (3 - c))
    return np.uint64(b)


def bitboard_to_board(b):
    """uint64 packed bitboard -> (4, 4) int8 exponent board."""
    b = int(b)
    board = np.zeros((4, 4), dtype=np.int8)
    for r in range(4):
        for c in range(4):
            board[r, c] = (b >> (16 * r + 4 * (3 - c))) & 0xF
    return board
