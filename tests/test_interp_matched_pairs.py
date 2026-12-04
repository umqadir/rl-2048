"""Tests for the H3 pair generators and the layer/position localization.

The generators carry the weight here. A matched pair that differs in more than the one
declared feature would make every recovered fraction downstream meaningless, so the
single-feature invariant is asserted explicitly, on the generated suites, against the
environment. The localization itself then runs on a randomly initialized net, where the
only meaningful assertions are that the numbers are finite, that the CIs are present, and
that the whole-layer control recovers everything, which it must by construction.
"""

import numpy as np
import pytest
import torch

from rl2048 import env
from rl2048.interp import matched_pairs, suites
from rl2048.interp.probes import merge_available, max_tile_position, CORNER_CELLS
from rl2048.model import PolicyValueNet, ValueNet

CPU = torch.device("cpu")


def _net(kind, seed=0):
    torch.manual_seed(seed)
    net = (PolicyValueNet() if kind == "ppo" else ValueNet()).to(CPU)
    net.eval()
    return net


@pytest.mark.parametrize("direction", [env.UP, env.DOWN, env.LEFT, env.RIGHT])
def test_merge_pairs_differ_in_exactly_the_declared_feature(direction):
    """The invariant, asserted directly rather than trusted from the generator."""
    suite = matched_pairs.merge_pairs(24, direction, seed=0, n_base=192)
    assert len(suite) == 24
    assert suite.clean.shape == (24, 4, 4)
    assert suite.action == direction
    assert matched_pairs.check_pair_invariants(suite)

    flat_clean = suite.clean.reshape(24, 16)
    flat_corrupted = suite.corrupted.reshape(24, 16)

    # Exactly one cell differs, and neither value is empty, so the empty count is untouched.
    differing = (flat_clean != flat_corrupted)
    assert np.array_equal(differing.sum(axis=1), np.full(24, 1))
    changed = np.argmax(differing, axis=1)
    rows = np.arange(24)
    assert np.all(flat_clean[rows, changed] != 0)
    assert np.all(flat_corrupted[rows, changed] != 0)

    # The declared feature flips on the chosen axis and holds on the other one.
    axis = matched_pairs.AXIS_OF[direction]
    other = [a for a in range(4) if a not in axis]
    clean_merges, corrupted_merges = merge_available(suite.clean), merge_available(suite.corrupted)
    assert np.all(clean_merges[:, axis])
    assert not np.any(corrupted_merges[:, axis])
    assert np.array_equal(clean_merges[:, other], corrupted_merges[:, other])

    # Nothing else the suite claims to control has moved.
    assert np.array_equal(env.legal_moves(suite.clean), env.legal_moves(suite.corrupted))
    assert np.array_equal(max_tile_position(suite.clean), max_tile_position(suite.corrupted))


def test_corner_pairs_differ_in_exactly_the_declared_feature():
    suite = matched_pairs.corner_pairs(24, seed=0, n_base=192)
    assert len(suite) == 24
    assert matched_pairs.check_pair_invariants(suite)

    # One transposition apart: same tiles, two cells swapped.
    differing = (suite.clean.reshape(24, 16) != suite.corrupted.reshape(24, 16))
    assert np.array_equal(differing.sum(axis=1), np.full(24, 2))
    assert np.array_equal(np.sort(suite.clean.reshape(24, 16), axis=1),
                          np.sort(suite.corrupted.reshape(24, 16), axis=1))

    corners = np.asarray(CORNER_CELLS)
    assert np.all(np.isin(max_tile_position(suite.clean), corners))
    assert not np.any(np.isin(max_tile_position(suite.corrupted), corners))
    assert np.array_equal(env.legal_moves(suite.clean), env.legal_moves(suite.corrupted))


def test_pair_suites_are_reproducible_from_the_seed():
    first = matched_pairs.merge_pairs(8, env.LEFT, seed=5, n_base=96)
    second = matched_pairs.merge_pairs(8, env.LEFT, seed=5, n_base=96)
    assert np.array_equal(first.clean, second.clean)
    assert np.array_equal(first.corrupted, second.corrupted)

    other = matched_pairs.merge_pairs(8, env.LEFT, seed=6, n_base=96)
    assert not np.array_equal(first.clean, other.clean)

    corner_first = matched_pairs.corner_pairs(8, seed=5, n_base=96)
    corner_second = matched_pairs.corner_pairs(8, seed=5, n_base=96)
    assert np.array_equal(corner_first.clean, corner_second.clean)


def test_invariant_check_catches_a_broken_suite():
    """A pair suite that quietly differs in a second cell must not pass the check."""
    suite = matched_pairs.merge_pairs(8, env.LEFT, seed=0, n_base=96)
    broken_boards = suite.corrupted.copy()
    broken_boards[0, 3, 3] = 9
    broken = matched_pairs.PairSuite(
        name=suite.name, feature=suite.feature, clean=suite.clean,
        corrupted=broken_boards, action=suite.action, seed=suite.seed)
    with pytest.raises(AssertionError):
        matched_pairs.check_pair_invariants(broken)


@pytest.mark.parametrize("kind", ["ppo", "td"])
def test_localization_runs_and_the_whole_layer_control_recovers_everything(kind):
    """Machinery check on a random net, plus the control that proves the patching path.

    Patching a whole layer must recover the entire clean-to-corrupted gap, because the head
    reads only the final residual stream. A whole-layer number away from 1.0 would mean the
    patch is not landing where it claims to.
    """
    net = _net(kind, seed=1)
    suite = matched_pairs.merge_pairs(32, env.LEFT, seed=0, n_base=192)
    result = matched_pairs.localize(net, suite, layers=[0, 3], positions=[0, 5, 15], device=CPU)

    assert result["suite"] == "merge_left"
    assert result["n_pairs"] == 32
    assert result["readout"] == ("logit:2" if kind == "ppo" else "value")
    assert np.isfinite(result["mean_gap"])

    assert len(result["by_cell"]) == 6
    for record in result["by_cell"]:
        assert record["layer"] in (0, 3)
        assert record["position"] in (0, 5, 15)
        assert np.isfinite(record["recovered_fraction"])
        lo, hi = record["recovered_fraction_ci95"]
        assert np.isfinite(lo) and np.isfinite(hi)
        assert lo <= hi

    assert len(result["by_layer"]) == 2
    for record in result["by_layer"]:
        assert record["recovered_fraction"] == pytest.approx(1.0, abs=1e-4)


def test_localization_covers_every_layer_and_cell_by_default():
    net = _net("ppo", seed=2)
    suite = matched_pairs.corner_pairs(16, seed=0, n_base=192)
    result = matched_pairs.localize(net, suite, device=CPU)
    n_layers = net.trunk.config.n_layers
    n_positions = net.trunk.config.n_positions
    assert len(result["by_cell"]) == n_layers * n_positions
    assert len(result["by_layer"]) == n_layers
    assert result["readout"] == "value"   # the corner suite is not about one action
    assert {r["layer"] for r in result["by_cell"]} == set(range(n_layers))
    assert {r["position"] for r in result["by_cell"]} == set(range(n_positions))


def test_localization_refuses_a_suite_that_fails_its_invariant():
    net = _net("ppo", seed=3)
    suite = matched_pairs.merge_pairs(8, env.UP, seed=0, n_base=96)
    broken = matched_pairs.PairSuite(
        name=suite.name, feature=suite.feature, clean=suite.clean,
        corrupted=suite.clean.copy(), action=suite.action, seed=suite.seed)
    with pytest.raises(AssertionError):
        matched_pairs.localize(net, broken, device=CPU)


def test_suite_seeds_never_touch_reported_game_sets():
    """Interp suites must not be built from games that produce a reported number.

    The frozen eval set is seeds 0..999 and the head-ablation play-strength set is
    2000..2199. A suite built on those games would measure the network on the very games
    behind a headline number, and the failure is silent: the boards look perfectly
    ordinary. An earlier version of the pair generator resolved its default seed to game
    seeds 500..531, inside the eval set, which is what this test exists to keep out.
    """
    import pytest

    from rl2048.interp import suites

    with pytest.raises(ValueError, match="reserved range"):
        suites.sample_board_suite(n_boards=8, seed=500, n_games=32)
    with pytest.raises(ValueError, match="reserved range"):
        suites.sample_board_suite(n_boards=8, seed=2100, n_games=32)

    # The pair generator's own default must resolve to held-out games.
    default_base = suites.SUITE_SEED_BASE + matched_pairs.PAIR_SEED_OFFSET + 0
    assert default_base >= suites.SUITE_SEED_BASE
    suites.assert_seeds_held_out(default_base, 32)
