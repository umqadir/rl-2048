"""Proof tests for the D4 group: the env identity, the discovered action permutations,
closure, inverses, and the permutations being a genuine group representation.

Every equivariance claim in the interpretability phase is downstream of the action
permutations in rl2048.symmetry, so they are not taken on trust here. The permutations
are re-derived by brute-force search against the environment over a large random board
suite and compared against the frozen table, and the equivariance identity itself is
checked action by action on the same suite.
"""

import numpy as np
import pytest

from rl2048 import env
from rl2048 import symmetry


SUITE = symmetry.random_boards(50000, seed=11)
SMALL = symmetry.random_boards(2000, seed=12)


@pytest.mark.parametrize("element", symmetry.D4_ELEMENTS, ids=lambda e: e.name)
def test_equivariance_identity_over_50k_boards(element):
    """move(g(board), p[a]) equals g(move(board, a)), with equal rewards and flags."""
    assert symmetry.verify_equivariance(element, SUITE)


@pytest.mark.parametrize("element", symmetry.D4_ELEMENTS, ids=lambda e: e.name)
def test_discovered_permutation_matches_frozen_table(element):
    """Brute-force search over the suite finds exactly the frozen permutation."""
    discovered = symmetry.discover_action_permutation(element.transform, SUITE)
    assert discovered == element.action_perm
    assert discovered == symmetry.ACTION_PERMUTATIONS[element.name]


def test_permutations_are_bijections():
    """Each action permutation is a permutation of {0, 1, 2, 3}."""
    for element in symmetry.D4_ELEMENTS:
        assert sorted(element.action_perm) == [0, 1, 2, 3]


def test_transforms_are_distinct():
    """The eight transforms are eight different maps, not duplicates under other names."""
    boards = SMALL
    images = [element.transform(boards) for element in symmetry.D4_ELEMENTS]
    for i in range(len(images)):
        for j in range(i + 1, len(images)):
            assert not np.array_equal(images[i], images[j])


@pytest.mark.parametrize("element", symmetry.D4_ELEMENTS, ids=lambda e: e.name)
def test_inverse_undoes_transform(element):
    """Composing an element with its inverse is the identity on boards, both ways round."""
    boards = SMALL
    assert np.array_equal(element.inverse(element.transform(boards)), boards)
    assert np.array_equal(element.transform(element.inverse(boards)), boards)


def test_group_closure_on_boards():
    """Composing any two elements lands on an element of the group."""
    boards = SMALL
    for g in symmetry.D4_ELEMENTS:
        for h in symmetry.D4_ELEMENTS:
            composed = symmetry.find_element(lambda b: g.transform(h.transform(b)), boards)
            assert composed.name in symmetry.ELEMENTS_BY_NAME


def test_action_permutations_are_a_group_representation():
    """The permutation of a composition equals the composition of the permutations.

    This is the homomorphism property, and it is the algebraic reason the permutations
    can be trusted: they are not eight independent lookups but one consistent map from
    board symmetries to action relabelings.
    """
    boards = SMALL
    for g in symmetry.D4_ELEMENTS:
        for h in symmetry.D4_ELEMENTS:
            composed = symmetry.find_element(lambda b: g.transform(h.transform(b)), boards)
            expected = symmetry.compose_permutations(g.action_perm, h.action_perm)
            assert composed.action_perm == expected, f"{g.name} after {h.name}"


def test_inverse_permutation_is_the_inverse_elements_permutation():
    """An element's permutation composed with its inverse's is the identity permutation."""
    for element in symmetry.D4_ELEMENTS:
        inverse = symmetry.find_element(element.inverse, SMALL)
        assert symmetry.compose_permutations(inverse.action_perm, element.action_perm) == (0, 1, 2, 3)


def test_legality_is_equivariant():
    """The legal-move mask of a transformed board is the permuted mask of the original.

    H1 compares masked policy distributions, so this has to hold or the comparison is
    between distributions over different supports.
    """
    boards = SMALL
    legal = env.legal_moves(boards)
    for element in symmetry.D4_ELEMENTS:
        legal_g = env.legal_moves(element.transform(boards))
        assert np.array_equal(legal_g, symmetry.permute_action_logits(legal, element))


def test_permute_action_logits_moves_entries_to_permuted_slots():
    """Entry a of a value vector lands at slot p[a]."""
    values = np.arange(8, dtype=np.float64).reshape(2, 4)
    for element in symmetry.D4_ELEMENTS:
        out = symmetry.permute_action_logits(values, element)
        for a in range(4):
            assert np.array_equal(out[:, element.action_perm[a]], values[:, a])


def test_permute_actions_matches_logit_permutation():
    """Permuting an argmax index agrees with taking the argmax of the permuted logits."""
    rng = np.random.Generator(np.random.PCG64(13))
    logits = rng.random((512, 4))
    best = logits.argmax(axis=1)
    for element in symmetry.D4_ELEMENTS:
        permuted = symmetry.permute_action_logits(logits, element)
        assert np.array_equal(permuted.argmax(axis=1), symmetry.permute_actions(best, element))


def test_permute_actions_passes_through_no_legal_move():
    """The -1 no-legal-move sentinel survives the permutation."""
    actions = np.array([-1, 0, 1, 2, 3])
    for element in symmetry.D4_ELEMENTS:
        out = symmetry.permute_actions(actions, element)
        assert out[0] == -1
        assert np.array_equal(out[1:], np.asarray(element.action_perm))


def test_cell_source_matches_board_transform():
    """Indexing flat cells by cell_source reproduces the board transform itself.

    Activation patching between a board and its image relies on this, since it aligns
    per-cell activations the same way the transform moves tiles.
    """
    boards = SMALL
    flat = boards.reshape(-1, 16)
    for element in symmetry.D4_ELEMENTS:
        expected = element.transform(boards).reshape(-1, 16)
        assert np.array_equal(flat[:, element.cell_source], expected)
        assert np.array_equal(symmetry.permute_cells(flat, element), expected)


def test_discovery_rejects_a_degenerate_suite():
    """A suite of empty boards cannot pin down a permutation, and the search says so."""
    empty = np.zeros((16, 4, 4), dtype=np.int8)
    with pytest.raises(ValueError):
        symmetry.discover_action_permutation(symmetry.rotate_90, empty)
