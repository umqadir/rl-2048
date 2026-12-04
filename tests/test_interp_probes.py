"""Tests for the H2 probe targets and the probe-and-validate machinery.

Two different things are checked. The ground-truth feature functions are the definition of
what H2 claims to have found, so they are pinned against hand-worked boards. The probe
training and causal validation then run end to end on a randomly initialized net: none of
those numbers mean anything, and the test only asks that the machinery produces the
structures and confidence intervals it promises.
"""

import numpy as np
import pytest
import torch

from rl2048 import env
from rl2048.interp import probes, suites
from rl2048.model import PolicyValueNet, ValueNet

CPU = torch.device("cpu")

SUITE = suites.sample_board_suite(n_boards=128, seed=suites.SUITE_SEED_BASE, n_games=16)

# A hand-worked board. Row 0 holds a mergeable pair of 2s, row 2 is empty, the largest
# tile (exponent 5) sits at flat index 7, every row is ordered and no column is.
HAND = np.array([[[1, 1, 0, 0],
                  [2, 3, 4, 5],
                  [0, 0, 0, 0],
                  [1, 2, 3, 4]]], dtype=np.int8)


def _net(kind, seed=0):
    torch.manual_seed(seed)
    net = (PolicyValueNet() if kind == "ppo" else ValueNet()).to(CPU)
    net.eval()
    return net


def test_empty_count_ground_truth():
    assert probes.empty_count(HAND)[0] == 6.0
    assert probes.empty_count(np.zeros((1, 4, 4), dtype=np.int8))[0] == 16.0
    assert probes.empty_count(np.ones((1, 4, 4), dtype=np.int8))[0] == 0.0


def test_max_tile_position_ground_truth():
    assert probes.max_tile_position(HAND)[0] == 7
    # Ties resolve to the lowest flat index.
    tied = np.zeros((1, 4, 4), dtype=np.int8)
    tied[0, 1, 1] = 3
    tied[0, 2, 2] = 3
    assert probes.max_tile_position(tied)[0] == 5


def test_merge_available_ground_truth():
    available = probes.merge_available(HAND)[0]
    assert available[env.LEFT] and available[env.RIGHT]
    assert not available[env.UP] and not available[env.DOWN]


def test_merge_available_agrees_with_the_env_reward():
    """Merge availability is exactly a positive merge reward, on every board in the suite."""
    available = probes.merge_available(SUITE)
    for a in range(4):
        _, reward, _ = env.move(SUITE, a)
        assert np.array_equal(available[:, a], reward > 0)


def test_merge_availability_is_a_property_of_the_axis():
    """Up and down share a merge fact, and so do left and right, on 180k random boards.

    This is why the H3 merge pairs are built against an axis rather than a direction: no
    board pair can flip merge availability for up while holding it fixed for down, because
    both moves merge the same vertical pairs. The four declared per-direction booleans
    therefore carry two independent facts, which the write-up has to say out loud.
    """
    from rl2048 import symmetry

    for seed in (1, 2, 3):
        available = probes.merge_available(symmetry.random_boards(60000, seed=seed))
        assert np.array_equal(available[:, env.UP], available[:, env.DOWN])
        assert np.array_equal(available[:, env.LEFT], available[:, env.RIGHT])
    # The two axes are genuinely independent of each other, so this is not a trivial claim.
    available = probes.merge_available(symmetry.random_boards(60000, seed=4))
    assert not np.array_equal(available[:, env.UP], available[:, env.LEFT])


def test_monotonicity_ground_truth():
    assert probes.monotonic_row_count(HAND)[0] == 4.0
    assert probes.monotonic_col_count(HAND)[0] == 0.0
    ordered = np.array([[[1, 2, 3, 4]] * 4], dtype=np.int8)
    assert probes.monotonic_row_count(ordered)[0] == 4.0
    assert probes.monotonic_col_count(ordered)[0] == 4.0


def test_layer_activation_shapes():
    net = _net("ppo")
    pooled = probes.layer_activations(net, SUITE[:32], pooled=True, device=CPU)
    assert len(pooled) == net.trunk.config.n_layers
    assert pooled[0].shape == (32, net.trunk.config.d_model)

    per_position = probes.layer_activations(net, SUITE[:32], pooled=False, device=CPU)
    assert per_position[0].shape == (32, net.trunk.config.n_positions, net.trunk.config.d_model)

    chunked = probes.layer_activations(net, SUITE[:32], pooled=True, device=CPU, batch_size=7)
    assert np.allclose(pooled[0], chunked[0], atol=1e-5)


def test_probe_direction_for_a_multiclass_probe_is_the_corner_contrast():
    spec = [s for s in probes.PROBE_SPECS if s.name == "max_tile_position"][0]
    weight = np.zeros((16, 5))
    for cell in probes.CORNER_CELLS:
        weight[cell] = 1.0
    direction = probes.probe_direction(spec, weight)
    assert np.allclose(direction, 1.0)

    binary = [s for s in probes.PROBE_SPECS if s.name == "merge_axis_vertical"][0]
    assert np.array_equal(probes.probe_direction(binary, np.arange(5.0)), np.arange(5.0))


def test_declared_features_name_axes_and_never_directions():
    """The pre-registration reports merge availability by axis, so no spec may name a direction.

    The correction is not cosmetic: a probe called "merge_up" would claim a fact about a
    direction that the game does not have, since up and down merge the same pairs. Both axis
    probes are kept, and each carries the second direction of its axis as a secondary
    readout, because one axis-level feature still has to feed two separate decisions.
    """
    names = {spec.name for spec in probes.PROBE_SPECS}
    assert names == {"empty_count", "max_tile_position", "merge_axis_vertical",
                     "merge_axis_horizontal", "row_monotonicity", "col_monotonicity"}

    vertical = [s for s in probes.PROBE_SPECS if s.name == "merge_axis_vertical"][0]
    horizontal = [s for s in probes.PROBE_SPECS if s.name == "merge_axis_horizontal"][0]
    assert (vertical.readout, vertical.secondary_readouts) == ("logit:0", ("logit:1",))
    assert (horizontal.readout, horizontal.secondary_readouts) == ("logit:2", ("logit:3",))

    # The axis target is the axis fact, whichever of its directions is asked.
    available = probes.merge_available(SUITE)
    assert np.array_equal(vertical.target(SUITE), available[:, env.UP].astype(np.float64))
    assert np.array_equal(horizontal.target(SUITE), available[:, env.LEFT].astype(np.float64))
    assert not np.array_equal(vertical.target(SUITE), horizontal.target(SUITE))


def test_secondary_readouts_test_the_second_decision_of_the_axis():
    """One axis probe direction, read against both of its axis's logits, for a policy net.

    A value net has no logits, so its secondary readings would repeat the primary one and
    are skipped rather than reported as separate measurements.
    """
    spec = [s for s in probes.PROBE_SPECS if s.name == "merge_axis_vertical"][0]
    records = probes.run_probes(_net("ppo", seed=6), SUITE, specs=[spec], layers=[1],
                                device=CPU, seed=8)
    secondary = records[0]["causal_secondary"]
    assert len(secondary) == 1
    assert records[0]["causal"]["readout"] == "logit:0"
    assert secondary[0]["readout"] == "logit:1"
    assert np.isfinite(secondary[0]["effect"])
    assert np.isfinite(secondary[0]["effect_ci95"]).all()
    # Up and down are separate decisions, so the two readings are separate numbers.
    assert secondary[0]["effect"] != records[0]["causal"]["effect"]

    td_records = probes.run_probes(_net("td", seed=6), SUITE, specs=[spec], layers=[1],
                                   device=CPU, seed=8)
    assert td_records[0]["causal_secondary"] == []


@pytest.mark.parametrize("kind", ["ppo", "td"])
def test_probes_train_and_validate_end_to_end(kind):
    """Machinery check on a random net: structures, scores, and CIs all present and finite."""
    net = _net(kind, seed=1)
    specs = [s for s in probes.PROBE_SPECS if s.name in ("empty_count", "merge_axis_horizontal")]
    records = probes.run_probes(net, SUITE, specs=specs, layers=[0, 3], device=CPU, seed=7)
    assert len(records) == 4

    for record in records:
        assert record["feature"] in ("empty_count", "merge_axis_horizontal")
        assert record["layer"] in (0, 3)
        assert record["n_train"] + record["n_test"] == SUITE.shape[0]
        assert np.isfinite(record["test_score"])
        assert np.isfinite(record["baseline_score"])

        causal = record["causal"]
        assert np.isfinite(causal["effect"])
        lo, hi = causal["effect_ci95"]
        assert np.isfinite(lo) and np.isfinite(hi)
        assert lo <= causal["effect"] <= hi
        assert isinstance(causal["validated"], bool)
        assert causal["alpha"] > 0
        assert causal["hypothesis"]

    # A TD net has no action logits, so the merge hypothesis is tested on the value and
    # says so; a PPO net uses the declared logit contrast.
    merge = [r for r in records if r["feature"] == "merge_axis_horizontal"][0]
    if kind == "td":
        assert merge["causal"]["readout"] == "value"
        assert merge["causal"]["readout_fell_back_to_value"]
    else:
        assert merge["causal"]["readout"] == "logit:2"
        assert not merge["causal"]["readout_fell_back_to_value"]


def test_probe_scores_are_reproducible():
    net = _net("ppo", seed=2)
    specs = [s for s in probes.PROBE_SPECS if s.name == "empty_count"]
    first = probes.run_probes(net, SUITE, specs=specs, layers=[1], device=CPU, seed=3)
    second = probes.run_probes(net, SUITE, specs=specs, layers=[1], device=CPU, seed=3)
    assert first[0]["test_score"] == second[0]["test_score"]
    assert first[0]["causal"]["effect"] == second[0]["causal"]["effect"]


def test_negative_results_are_reported_not_hidden():
    """Every probe that fails validation comes back through negative_results."""
    records = [
        {"feature": "a", "causal": {"validated": True, "direction_as_predicted": True}},
        {"feature": "b", "causal": {"validated": False, "direction_as_predicted": True}},
        {"feature": "c", "causal": {"validated": True, "direction_as_predicted": False}},
    ]
    failed = {r["feature"] for r in probes.negative_results(records)}
    assert failed == {"b", "c"}


def test_zero_direction_is_refused():
    """A probe with no direction cannot be validated, and says so instead of dividing by zero."""
    net = _net("ppo", seed=4)
    spec = probes.PROBE_SPECS[0]
    with pytest.raises(ValueError):
        probes.validate_probe(net, SUITE[:8], 0, np.zeros(net.trunk.config.d_model), spec,
                              device=CPU)


def test_intervention_moves_the_readout_at_all():
    """A large push along some direction must change the readout, or nothing is being tested."""
    net = _net("ppo", seed=5)
    spec = probes.PROBE_SPECS[0]
    rng = np.random.Generator(np.random.PCG64(0))
    direction = rng.normal(size=net.trunk.config.d_model)
    result = probes.validate_probe(net, SUITE[:64], 2, direction, spec, alpha_scale=5.0,
                                   device=CPU)
    assert result["effect"] != 0.0
    assert result["alpha"] > 0
