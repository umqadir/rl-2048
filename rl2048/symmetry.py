"""The D4 symmetry group of the 2048 board, with action permutations proven against the env.

2048 is equivariant under the eight symmetries of the square (the dihedral group D4).
Rotate or reflect the board and the game does not change: the tiles slide and merge
exactly as before, and only the name of the move changes. A move that was "up" on the
original board is a move in the rotated direction on the rotated board. The
interpretability phase asks whether the learned network shares that symmetry, so the
symmetry itself has to be stated here with no room for doubt.

Board convention is the one fixed in env.py and never varies: a batch of boards is
(B, 4, 4) int8 exponents with row 0 at the top and column 0 at the left, and actions are
0 up, 1 down, 2 left, 3 right.

Two things live here. The eight board transforms are plain vectorized numpy. Each one
induces a permutation of the four actions: the action to take on the transformed board
so that the result matches the transformed result of the original action. Those
permutations are derived geometrically, because a move direction is a vector and rotates
or reflects with the board, but a derivation on paper is not evidence. So
discover_action_permutation searches for each permutation by brute force against the
environment and requires the answer to be unique on the board suite it is given. The
frozen ACTION_PERMUTATIONS constant is what that search returns, and the tests re-run the
search over a large random suite and assert equality against the constant.

The identity being enforced, for an element g with action permutation p, every action a
and every board, on the deterministic afterstate (no spawn):

    move(g(board), p[a]) == g(move(board, a))

with equal merge rewards and equal changed flags. Everything else in this module, and
every equivariance claim downstream of it, rests on that identity holding exactly.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import env


def identity(boards):
    """The identity element. Copies, so every transform here returns its own array."""
    return boards.copy()


def rotate_90(boards):
    """Quarter turn counterclockwise. Cell (r, c) lands at (3 - c, r)."""
    return np.ascontiguousarray(np.rot90(boards, k=1, axes=(1, 2)))


def rotate_180(boards):
    """Half turn. Cell (r, c) lands at (3 - r, 3 - c)."""
    return np.ascontiguousarray(np.rot90(boards, k=2, axes=(1, 2)))


def rotate_270(boards):
    """Quarter turn clockwise. Cell (r, c) lands at (c, 3 - r)."""
    return np.ascontiguousarray(np.rot90(boards, k=3, axes=(1, 2)))


def flip_horizontal(boards):
    """Mirror the columns left to right. Cell (r, c) lands at (r, 3 - c)."""
    return np.ascontiguousarray(boards[:, :, ::-1])


def flip_vertical(boards):
    """Mirror the rows top to bottom. Cell (r, c) lands at (3 - r, c)."""
    return np.ascontiguousarray(boards[:, ::-1, :])


def transpose(boards):
    """Reflect across the main diagonal. Cell (r, c) lands at (c, r)."""
    return np.ascontiguousarray(boards.transpose(0, 2, 1))


def anti_transpose(boards):
    """Reflect across the anti-diagonal. Cell (r, c) lands at (3 - c, 3 - r)."""
    return np.ascontiguousarray(boards[:, ::-1, ::-1].transpose(0, 2, 1))


# The action permutation of each element, verified by brute force against the env (see
# discover_action_permutation and tests/test_symmetry.py, which re-derives all eight over
# 50k random boards and asserts equality with this table). Entry a of a permutation is
# the action to take on the transformed board to reproduce the transformed afterstate of
# action a on the original board. Read with actions 0 up, 1 down, 2 left, 3 right:
# rotating the board a quarter turn counterclockwise turns an "up" move into a "left"
# move, reflecting left to right swaps left and right and leaves up and down alone, and
# reflecting across the main diagonal swaps the vertical moves with the horizontal ones.
ACTION_PERMUTATIONS = {
    "identity": (0, 1, 2, 3),
    "rotate_90": (2, 3, 1, 0),
    "rotate_180": (1, 0, 3, 2),
    "rotate_270": (3, 2, 0, 1),
    "flip_horizontal": (0, 1, 3, 2),
    "flip_vertical": (1, 0, 2, 3),
    "transpose": (2, 3, 0, 1),
    "anti_transpose": (3, 2, 1, 0),
}


def _cell_source(transform):
    """Where each cell of a transformed board came from, as flat row-major indices.

    Returns an array src of length 16 with src[q] = p meaning cell p of the original
    board lands at cell q of the transformed board. The trick is to transform a board
    whose cells hold their own flat index, which works because every transform here is
    pure index shuffling and never touches the values. Activations carry one vector per
    board cell, so indexing a per-cell tensor with this array applies the same geometric
    transform to the activations that the transform applies to the board.
    """
    labels = np.arange(16, dtype=np.int8).reshape(1, 4, 4)
    return transform(labels).reshape(16).astype(np.int64)


@dataclass(frozen=True, eq=False)
class D4Element:
    """One group element: its name, its board transform, its inverse, and its bookkeeping.

    action_perm is the frozen, env-verified permutation of the four actions. cell_source
    is the per-cell index map used to align activations between a board and its image.
    """

    name: str
    transform: Callable
    inverse: Callable
    action_perm: tuple
    cell_source: np.ndarray


def _element(name, transform, inverse):
    return D4Element(
        name=name,
        transform=transform,
        inverse=inverse,
        action_perm=ACTION_PERMUTATIONS[name],
        cell_source=_cell_source(transform),
    )


# The eight elements. The four reflections are their own inverses; the quarter turns
# invert each other.
D4_ELEMENTS = (
    _element("identity", identity, identity),
    _element("rotate_90", rotate_90, rotate_270),
    _element("rotate_180", rotate_180, rotate_180),
    _element("rotate_270", rotate_270, rotate_90),
    _element("flip_horizontal", flip_horizontal, flip_horizontal),
    _element("flip_vertical", flip_vertical, flip_vertical),
    _element("transpose", transpose, transpose),
    _element("anti_transpose", anti_transpose, anti_transpose),
)

ELEMENTS_BY_NAME = {e.name: e for e in D4_ELEMENTS}


def random_boards(n_boards, seed, max_exp=11, empty_prob=0.35):
    """Uniformly random exponent boards for verifying the group identities.

    These boards are not necessarily reachable by play, which does not matter: the
    equivariance identity is algebraic and must hold on every board, and unreachable
    boards are a strictly harder test than reachable ones. Empty cells are drawn at a
    fixed rate so that slides and merges both occur often. Board suites for the
    interpretability analyses come from real play instead (see rl2048.interp.suites).
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    boards = rng.integers(1, max_exp + 1, size=(n_boards, 4, 4)).astype(np.int8)
    boards[rng.random((n_boards, 4, 4)) < empty_prob] = 0
    return boards


def discover_action_permutation(transform, boards):
    """Search the env for the action permutation induced by a board transform.

    For each action a, this tries all four actions on the transformed boards and keeps
    the ones that reproduce the transformed afterstate, the same merge rewards, and the
    same changed flags. Exactly one action must survive, otherwise the permutation is not
    determined by the suite (too few or too degenerate boards) and this raises rather
    than guessing. This is what makes the permutations in ACTION_PERMUTATIONS evidence
    instead of assertion.
    """
    transformed = transform(boards)
    perm = []
    for a in range(4):
        after, reward, changed = env.move(boards, a)
        target = transform(after)
        matches = []
        for b in range(4):
            after_b, reward_b, changed_b = env.move(transformed, b)
            if (np.array_equal(after_b, target)
                    and np.array_equal(reward_b, reward)
                    and np.array_equal(changed_b, changed)):
                matches.append(b)
        if len(matches) != 1:
            raise ValueError(
                f"action {a} has {len(matches)} candidate images under this transform "
                f"({matches}); the board suite does not determine the permutation"
            )
        perm.append(matches[0])
    return tuple(perm)


def verify_equivariance(element, boards):
    """Check move(g(board), p[a]) == g(move(board, a)) for all four actions.

    Rewards and changed flags must match too. Raises on the first failure, naming the
    action, so a broken transform or permutation cannot pass silently.
    """
    transformed = element.transform(boards)
    for a in range(4):
        after, reward, changed = env.move(boards, a)
        after_g, reward_g, changed_g = env.move(transformed, element.action_perm[a])
        if not np.array_equal(after_g, element.transform(after)):
            raise AssertionError(f"{element.name}: afterstate mismatch for action {a}")
        if not np.array_equal(reward_g, reward):
            raise AssertionError(f"{element.name}: reward mismatch for action {a}")
        if not np.array_equal(changed_g, changed):
            raise AssertionError(f"{element.name}: changed mismatch for action {a}")
    return True


def find_element(transform, boards):
    """Name the group element whose board transform agrees with a given function.

    Used to identify compositions: composing two elements yields a third, and this finds
    which one it is by comparing the resulting boards. Raises if nothing matches, which
    would mean the composition escaped the group.
    """
    target = transform(boards)
    for element in D4_ELEMENTS:
        if np.array_equal(element.transform(boards), target):
            return element
    raise ValueError("no D4 element reproduces this transform on the given boards")


def compose_permutations(outer, inner):
    """Action permutation of a composed transform g(h(board)).

    Applying h then g to a board composes the permutations the same way round: taking
    action a on the original board corresponds to action inner[a] on h(board), and that
    action in turn corresponds to outer[inner[a]] on g(h(board)).
    """
    return tuple(outer[inner[a]] for a in range(4))


def apply_element(boards, element):
    """Transform a batch of boards by a group element."""
    return element.transform(boards)


def permute_action_logits(values, element):
    """Move each action's entry to the slot that action occupies on the transformed board.

    Takes (..., 4) values (logits, probabilities, or action values) and returns the
    vector a perfectly equivariant network would produce on the transformed board. Entry
    a of the input belongs at slot p[a] of the output, which is the "g applied to
    policy(s)" side of the H1 comparison.
    """
    out = np.empty_like(values)
    out[..., np.asarray(element.action_perm)] = values
    return out


def permute_actions(actions, element):
    """Map chosen action indices through the element's action permutation.

    A negative action means the board had no legal move (the convention used by the
    policies in rl2048.baselines) and is passed through untouched.
    """
    perm = np.asarray(element.action_perm)
    actions = np.asarray(actions)
    return np.where(actions >= 0, perm[np.clip(actions, 0, 3)], actions)


def permute_cells(values, element):
    """Apply a board transform to a per-cell tensor, e.g. (B, 16, d_model) activations.

    Cell q of the output takes cell cell_source[q] of the input, exactly as the board
    transform moves tiles, so activations of a board and of its image line up cell by
    cell.
    """
    return values[:, element.cell_source]
