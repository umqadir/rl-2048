"""Baseline policies with a uniform signature.

Every policy is a callable f(boards, rng) -> actions, where boards is (B, 4, 4)
int8 and actions is (B,) int64 with each entry the chosen action (0..3) or -1 when
the board has no legal move. rng is a numpy Generator; policies that do not need
randomness accept it and ignore it.
"""

import numpy as np

from . import env
from . import heuristic


def random_legal(boards, rng):
    """Uniformly random over the legal moves of each board."""
    legal = env.legal_moves(boards)
    priority = rng.random(legal.shape)
    priority[~legal] = -1.0
    actions = priority.argmax(axis=1).astype(np.int64)
    actions[~legal.any(axis=1)] = -1
    return actions


def greedy_merge(boards, rng=None):
    """Pick the move with the largest one-step merge reward.

    Illegal moves are excluded. Ties are broken by fixed action order (0 up,
    1 down, 2 left, 3 right). Returns -1 for a board with no legal move.
    """
    n = boards.shape[0]
    scores = np.full((n, 4), -1.0)
    for a in range(4):
        _, reward, changed = env.move(boards, a)
        scores[:, a] = np.where(changed, reward.astype(np.float64), -1.0)
    actions = scores.argmax(axis=1).astype(np.int64)
    actions[scores.max(axis=1) < 0] = -1
    return actions


def _expectimax_actions(boards, depth):
    n = boards.shape[0]
    actions = np.empty(n, dtype=np.int64)
    for i in range(n):
        actions[i] = heuristic.choose_action(heuristic.board_to_bitboard(boards[i]), depth)
    return actions


def expectimax_d2(boards, rng=None):
    """Expectimax search to depth 2 with the frozen heuristic."""
    return _expectimax_actions(boards, 2)


def expectimax_d3(boards, rng=None):
    """Expectimax search to depth 3 with the frozen heuristic."""
    return _expectimax_actions(boards, 3)
