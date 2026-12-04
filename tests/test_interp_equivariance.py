"""Tests for the H1 equivariance metric, anchored at both ends.

The load-bearing tests here are the two sanity anchors. A hand-built policy that is
exactly D4-equivariant by construction must score zero, and a hand-built policy that is
deliberately frame-dependent must score clearly above zero. Together they prove the metric
is wired the right way round and is sensitive in both directions; without them, a number
measured on a trained network could mean anything, including nothing. The random-init
networks in the remaining tests exercise the machinery only, and none of their numbers are
interpretable.
"""

import numpy as np
import pytest
import torch

from rl2048 import checkpoint
from rl2048 import symmetry
from rl2048.interp import equivariance, hooks, suites
from rl2048.model import PolicyValueNet, ValueNet, TrunkConfig

CPU = torch.device("cpu")

# A small suite of real played positions, generated with no reference to any network.
SUITE = suites.sample_board_suite(n_boards=192, seed=suites.SUITE_SEED_BASE, n_games=16)

NON_STABILIZER = [e for e in symmetry.D4_ELEMENTS
                  if e.name not in equivariance.NON_EQUIVARIANT_REFERENCE_STABILIZER]


def _net(kind, seed=0):
    torch.manual_seed(seed)
    net = (PolicyValueNet() if kind == "ppo" else ValueNet()).to(CPU)
    net.eval()
    return net


def _by_element(records):
    return {r["element"]: r for r in records}


def test_suite_is_reproducible_and_playable():
    again = suites.sample_board_suite(n_boards=192, seed=suites.SUITE_SEED_BASE, n_games=16)
    assert np.array_equal(SUITE, again)
    assert SUITE.shape == (192, 4, 4)
    assert SUITE.dtype == np.int8
    other = suites.sample_board_suite(n_boards=192, seed=suites.SUITE_SEED_BASE + 500, n_games=16)
    assert not np.array_equal(SUITE, other)


def test_anchor_equivariant_reference_scores_zero_kl():
    """ANCHOR. A policy scoring afterstates by empty cells is exactly D4-equivariant.

    Every group element must come back at zero KL and perfect decision agreement. If this
    fails, the metric is measuring something other than equivariance and no result
    downstream of it is worth reading.
    """
    records = equivariance.policy_equivariance(equivariance.empty_cell_reference_logits, SUITE)
    assert len(records) == 8
    for record in records:
        assert record["mean_kl"] < 1e-9, record
        assert record["max_kl"] < 1e-9, record
        assert record["decision_agreement_tie_tolerant"] == 1.0, record


def test_anchor_non_equivariant_reference_scores_clearly_nonzero_kl():
    """ANCHOR. A policy that always leans up is not equivariant, and the metric must say so.

    Only the two elements that fix the "up" direction (the identity and the left-right
    mirror) may score zero. The other six must be clearly above zero, so the metric is
    proven sensitive and not merely proven quiet.
    """
    records = _by_element(
        equivariance.policy_equivariance(equivariance.always_up_reference_logits, SUITE))
    for element in NON_STABILIZER:
        record = records[element.name]
        assert record["mean_kl"] > 0.05, record
        assert record["mean_kl_ci95"][0] > 0.0, record
        assert record["decision_agreement_tie_tolerant"] < 1.0, record


def test_anchor_non_equivariant_reference_is_clean_on_its_stabilizer():
    """The always-up policy is genuinely equivariant under the elements that fix "up"."""
    records = _by_element(
        equivariance.policy_equivariance(equivariance.always_up_reference_logits, SUITE))
    for name in equivariance.NON_EQUIVARIANT_REFERENCE_STABILIZER:
        assert records[name]["mean_kl"] < 1e-9, records[name]
        assert records[name]["decision_agreement_tie_tolerant"] == 1.0


def test_anchor_invariant_reference_value_function():
    """ANCHOR, value side. V = empty-cell count is exactly D4-invariant."""
    records = equivariance.value_equivariance(equivariance.empty_cell_reference_values, SUITE)
    assert len(records) == 8
    for record in records:
        assert record["mean_abs_value_diff"] == 0.0, record
        assert record["value_spearman"] == pytest.approx(1.0), record
        assert record["decision_agreement_tie_tolerant"] == 1.0, record


def test_anchor_non_invariant_reference_value_function():
    """ANCHOR, value side. A row-weighted value is frame-dependent and must fail the metric."""
    records = _by_element(
        equivariance.value_equivariance(equivariance.row_index_reference_values, SUITE))
    for element in NON_STABILIZER:
        record = records[element.name]
        assert record["mean_abs_value_diff"] > 0.0, record
        assert record["mean_abs_value_diff_ci95"][0] > 0.0, record
        assert record["decision_agreement_tie_tolerant"] < 1.0, record
    for name in equivariance.NON_EQUIVARIANT_REFERENCE_STABILIZER:
        assert records[name]["mean_abs_value_diff"] == 0.0
        assert records[name]["decision_agreement_tie_tolerant"] == 1.0


def test_identity_element_is_always_clean():
    """Whatever the net, the identity element must score exactly zero: a plumbing check."""
    net = _net("ppo")
    records = _by_element(equivariance.policy_equivariance(hooks.make_logit_fn(net), SUITE))
    assert records["identity"]["mean_kl"] == pytest.approx(0.0, abs=1e-9)
    assert records["identity"]["decision_agreement"] == 1.0

    vnet = _net("td")
    vrecords = _by_element(equivariance.value_equivariance(hooks.make_value_fn(vnet), SUITE))
    assert vrecords["identity"]["mean_abs_value_diff"] == pytest.approx(0.0, abs=1e-9)
    assert vrecords["identity"]["decision_agreement"] == 1.0


def test_legality_equivariance_is_asserted():
    """The metric refuses to compare distributions whose supports do not correspond."""
    element = symmetry.ELEMENTS_BY_NAME["rotate_90"]
    legal = np.array([[True, False, True, True]])
    correct = symmetry.permute_action_logits(legal, element)
    equivariance._assert_legality_is_equivariant(legal, correct, element)
    with pytest.raises(AssertionError):
        equivariance._assert_legality_is_equivariant(legal, np.array([[True] * 4]), element)


def test_metrics_on_a_random_net_are_finite():
    """Machinery check on random weights. The numbers mean nothing; being finite is the test."""
    records = equivariance.net_equivariance(_net("ppo"), SUITE, device=CPU)
    assert len(records) == 8
    for record in records:
        assert np.isfinite(record["mean_kl"])
        assert record["mean_kl"] >= 0.0
        assert np.isfinite(record["mean_kl_ci95"]).all()
        assert 0.0 <= record["decision_agreement"] <= 1.0

    vrecords = equivariance.net_equivariance(_net("td"), SUITE, device=CPU)
    for record in vrecords:
        assert np.isfinite(record["mean_abs_value_diff"])
        assert np.isfinite(record["value_spearman"])
        assert 0.0 <= record["decision_agreement"] <= 1.0


def test_masked_log_softmax_matches_torch_and_zeroes_illegal():
    rng = np.random.Generator(np.random.PCG64(3))
    logits = rng.normal(size=(64, 4))
    legal = rng.random((64, 4)) < 0.7
    legal[~legal.any(axis=1), 0] = True
    probs = equivariance.masked_probs(logits, legal)
    assert np.all(probs[~legal] == 0.0)
    assert np.allclose(probs.sum(axis=1), 1.0)

    reference = torch.softmax(
        torch.from_numpy(np.where(legal, logits, -1e30)), dim=-1).numpy()
    assert np.allclose(probs, reference, atol=1e-9)


@pytest.mark.parametrize("kind", ["ppo", "td"])
def test_whole_layer_aligned_patch_reproduces_the_original_run(kind):
    """The trunk is permutation-equivariant after the embedding, and this proves it.

    Transplanting every cell of an aligned layer from the s run into the g s run gives back
    the s run's own output, at any layer, because the blocks are permutation-equivariant
    over cell tokens and the readout is a mean-pool. That is why the whole-layer recovered
    fraction below is a control rather than a localization.
    """
    net = _net(kind, seed=1)
    element = symmetry.ELEMENTS_BY_NAME["rotate_90"]
    boards = SUITE[:64]
    boards_g = element.transform(boards)

    def read(out):
        return (out[0] if isinstance(out, tuple) else out)

    original = read(hooks.run_with_interventions(net, boards))
    residuals = hooks.capture_residuals(net, boards)
    for layer in range(net.trunk.config.n_layers):
        aligned = symmetry.permute_cells(residuals[layer], element)
        patched = read(hooks.run_with_interventions(
            net, boards_g, patches={layer: (None, aligned)}))
        assert torch.allclose(original, patched, atol=1e-4), f"layer {layer}"


@pytest.mark.parametrize("kind", ["ppo", "td"])
def test_patch_localization_runs_and_whole_layer_sweep_is_flat(kind):
    net = _net(kind, seed=2)
    element = symmetry.ELEMENTS_BY_NAME["transpose"]
    result = equivariance.patch_equivariance_by_layer(net, SUITE[:64], element, device=CPU)

    assert result["element"] == "transpose"
    assert len(result["layers"]) == net.trunk.config.n_layers
    assert np.isfinite(result["baseline_error"])
    for record in result["layers"]:
        assert np.isfinite(record["error_after_patch"])
        assert np.isfinite(record["recovered_fraction"])

    # Architecturally forced: every layer gives the same answer for a whole-layer patch.
    errors = [record["error_after_patch"] for record in result["layers"]]
    assert max(errors) - min(errors) < 1e-4


def test_patch_localization_on_a_position_subset_is_informative():
    """Patching a subset of cells is the granularity that can differ layer to layer."""
    net = _net("ppo", seed=3)
    element = symmetry.ELEMENTS_BY_NAME["rotate_180"]
    result = equivariance.patch_equivariance_by_layer(
        net, SUITE[:64], element, positions=[0, 1, 2, 3], device=CPU)
    assert result["positions"] == [0, 1, 2, 3]
    for record in result["layers"]:
        assert np.isfinite(record["recovered_fraction"])


def test_across_checkpoints_returns_tidy_records(tmp_path):
    """The longitudinal call gives flat records carrying env_steps, ready to plot."""
    torch.manual_seed(4)
    config = TrunkConfig()
    net = ValueNet(config).to(CPU)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    config_dict = {
        "trunk": {k: getattr(config, k) for k in config.__dataclass_fields__},
        "reward_scale": 128.0,
        "gamma": 1.0,
    }
    paths = [checkpoint.save_checkpoint(str(tmp_path), "td", 0, steps, net, optimizer,
                                        config_dict, wall_time=1.0)
             for steps in (100000, 200000)]

    records = equivariance.equivariance_across_checkpoints(paths, SUITE[:32], device=CPU)
    assert len(records) == 16
    assert {r["env_steps"] for r in records} == {100000, 200000}
    for record in records:
        assert record["algo"] == "td"
        assert record["seed"] == 0
        assert record["element"] in symmetry.ELEMENTS_BY_NAME
        assert np.isfinite(record["mean_abs_value_diff"])
