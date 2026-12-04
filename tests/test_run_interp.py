"""Tests for the interpretability runner in scripts/08_run_interp.py.

The runner is orchestration, so this checks the things orchestration can get wrong: which
run it picks, which checkpoint it reads, whether both algorithms survive the whole pipeline,
and whether every promised file comes out with the keys the write-up will cite. The networks
here are randomly initialized and none of the numbers they produce mean anything, which is
exactly why the assertions are about structure rather than about values.

The one number that is asserted is the whole-layer patch control, and it is the number that
has to be right no matter what the weights are. Its expected value is not the same for both
algorithms and that is not a fudge, it is what the metric algebra says. In H3 the readout is
a raw logit contrast or a raw value, so transplanting a whole layer transplants the whole
clean-to-corrupted gap and the recovered fraction is exactly 1.0 for either net. In H1 it is
1.0 for a value net, whose metric is |V(g s) - V(s)|, but not for a policy net, whose metric
compares policy(g s) against g policy(s) while a patched run produces policy(s). What is
architecturally forced in both H1 cases is that the number is identical at every layer, and
that flatness is the property that makes the whole-layer patch a control and not a
localization. Both facts are pinned below.

Everything runs in --quick mode on tiny suites against checkpoints written here, so no
trained model and no external disk is needed. The pipeline is run once per algorithm and
every test that reads its output shares that run: the runner does the same work on every
call, so running it per test would cost minutes of wall clock to test the same thing twice.
"""

import contextlib
import importlib.util
import io
import json
import os
import sys

import numpy as np
import pytest
import torch

from rl2048 import checkpoint
from rl2048.model import PolicyValueNet, TrunkConfig, ValueNet

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")

CPU = torch.device("cpu")

HYPOTHESIS_FILES = ("h1_equivariance.json", "h2_probes.json", "h3_matched_pairs.json",
                    "h4_head_ablation.json", "interp_summary.json")

FIGURE_FILES = ("h1_equivariance_over_training.png", "h1_localization.png",
                "h2_probe_accuracy_by_layer.png", "h3_localization.png",
                "h4_head_ablation.png")


def _load_script(name):
    """Import a numbered script by path, since scripts/ is not a package."""
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""),
                                                  os.path.join(SCRIPTS, name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SCRIPT = _load_script("08_run_interp.py")


def _write_run(runs_dir, algo, seed, steps=(100000, 200000), torch_seed=0):
    """A run directory holding real checkpoints of a randomly initialized net.

    The payload is whatever rl2048.checkpoint.save_checkpoint writes, built the same way the
    training loops build it, so the runner is reading the same file shape it will read on the
    rented box. The weights are random, which is the point: the runner has to work before
    anything is known about what the trained network does.
    """
    torch.manual_seed(torch_seed)
    config = TrunkConfig()
    net = (PolicyValueNet(config) if algo == "ppo" else ValueNet(config)).to(CPU)
    net.eval()
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    config_dict = {
        "trunk": {k: getattr(config, k) for k in config.__dataclass_fields__},
        "reward_scale": 128.0,
        "gamma": 0.997 if algo == "ppo" else 1.0,
    }
    return [checkpoint.save_checkpoint(str(runs_dir), algo, seed, step, net, optimizer,
                                       config_dict, wall_time=1.0)
            for step in steps]


def _run_main(runs_dir, out_dir, figures_dir, algo=None, seed=None, agents_eval=None,
              extra=()):
    """Drive the runner exactly as the command line does, in quick mode on the CPU.

    Returns whatever it printed, since the text summary is the thing the lead reads and is
    therefore worth asserting on.
    """
    argv = ["08_run_interp.py", "--quick", "--runs-dir", str(runs_dir),
            "--out-dir", str(out_dir), "--figures-dir", str(figures_dir), "--device", "cpu"]
    if algo is not None:
        argv += ["--algo", algo]
    if seed is not None:
        argv += ["--seed", str(seed)]
    if agents_eval is not None:
        argv += ["--agents-eval", str(agents_eval)]
    argv += list(extra)

    captured = io.StringIO()
    original = sys.argv
    sys.argv = argv
    try:
        with contextlib.redirect_stdout(captured):
            SCRIPT.main()
    finally:
        sys.argv = original
    return captured.getvalue()


def _read(out_dir, name):
    with open(os.path.join(str(out_dir), name)) as f:
        return json.load(f)


@pytest.fixture(scope="module", params=["td", "ppo"])
def quick_run(request, tmp_path_factory):
    """One --quick pipeline per algorithm, shared by every test that reads its output.

    Both algorithms go through the fixture because which one wins is not knowable here, and
    the two decision readouts are different code paths: the masked action logits for PPO and
    the greedy one-ply afterstate value for TD. Every test below therefore runs twice.
    """
    algo = request.param
    base = tmp_path_factory.mktemp(f"interp_{algo}")
    runs_dir, out_dir, figures_dir = base / "runs", base / "interp", base / "figures"
    _write_run(runs_dir, algo, 1, steps=(100000, 200000), torch_seed=3)
    text = _run_main(runs_dir, out_dir, figures_dir, algo=algo, seed=1)
    return {"algo": algo, "runs_dir": runs_dir, "out_dir": out_dir,
            "figures_dir": figures_dir, "text": text}


def test_quick_sizes_are_small_enough_to_be_a_smoke_test():
    """--quick must shrink every suite, or it is not a smoke test but a slow run."""
    for name, value in SCRIPT.QUICK_SIZES.items():
        assert value > 0
    assert SCRIPT.QUICK_SIZES["ablation_games"] < SCRIPT.PREREGISTERED_ABLATION_GAMES


def test_position_subsets_are_the_d4_orbits_of_the_cells():
    """The subsets H1 localizes over must be closed under every board transform.

    This is the reason the subsets are the ones they are: a D4 element permutes cells, so a
    subset it can map out of itself would mix two different questions in one patch.
    """
    from rl2048 import symmetry

    covered = sorted(c for cells in SCRIPT.POSITION_SUBSETS.values() for c in cells)
    assert covered == list(range(16))
    for cells in SCRIPT.POSITION_SUBSETS.values():
        for element in symmetry.D4_ELEMENTS:
            images = {int(element.cell_source[c]) for c in cells}
            assert images == set(cells), element.name


def test_selection_needs_an_explicit_run_when_no_eval_exists(tmp_path):
    """Without eval results the winner is unknowable, and the runner says so instead of guessing."""
    missing = tmp_path / "agents_eval.json"
    with pytest.raises(SystemExit) as excinfo:
        SCRIPT.select_run(str(missing))
    assert "--algo" in str(excinfo.value) and "--seed" in str(excinfo.value)

    algo, seed, why = SCRIPT.select_run(str(missing), algo="td", seed=2)
    assert (algo, seed) == ("td", 2)
    assert "explicit" in why


def test_selection_picks_the_single_highest_mean_eval_score(tmp_path):
    """The pre-registered rule: one run, the best mean score, whichever algorithm it is."""
    path = tmp_path / "agents_eval.json"
    path.write_text(json.dumps({
        "ppo_seed0": {"algo": "ppo", "seed": 0, "metrics": {"mean_score": 3000.0}},
        "ppo_seed1": {"algo": "ppo", "seed": 1, "metrics": {"mean_score": 3500.0}},
        "td_seed0": {"algo": "td", "seed": 0, "metrics": {"mean_score": 21000.0}},
        "td_seed1": {"algo": "td", "seed": 1, "metrics": {"mean_score": 19000.0}},
    }))
    algo, seed, why = SCRIPT.select_run(str(path))
    assert (algo, seed) == ("td", 0)
    assert "21000" in why

    # Naming only the algorithm picks the best seed within it, which is the same rule.
    assert SCRIPT.select_run(str(path), algo="ppo")[:2] == ("ppo", 1)
    # A run that was never evaluated cannot be selected by a rule about eval scores.
    with pytest.raises(SystemExit):
        SCRIPT.select_run(str(path), algo=None, seed=9)


def test_find_checkpoints_returns_every_saved_step_and_skips_latest(tmp_path):
    """H1 is longitudinal, so it needs all of them, in training order and with no duplicate."""
    _write_run(tmp_path, "td", 0, steps=(100000, 400000, 200000))
    paths = SCRIPT.find_checkpoints(str(tmp_path), "td", 0)
    assert [SCRIPT.env_steps_of(p) for p in paths] == [100000, 200000, 400000]
    assert not any("latest" in p for p in paths)
    with pytest.raises(SystemExit):
        SCRIPT.find_checkpoints(str(tmp_path), "ppo", 0)


def test_most_implicated_layer_scores_by_the_mean_over_cells():
    records = [
        {"layer": 0, "position": 0, "recovered_fraction": 0.1},
        {"layer": 0, "position": 1, "recovered_fraction": 0.1},
        {"layer": 2, "position": 0, "recovered_fraction": 0.9},
        {"layer": 2, "position": 1, "recovered_fraction": 0.7},
    ]
    assert SCRIPT.most_implicated_layer(records) == 2
    assert SCRIPT.most_implicated_layer([]) is None
    assert SCRIPT.most_implicated_layer(
        [{"layer": 1, "position": 0, "recovered_fraction": float("nan")}]) is None


def test_implicated_head_sets_carry_their_provenance_and_do_not_repeat():
    """Combinations come from evidence, and the same heads twice is one experiment."""
    torch.manual_seed(0)
    net = ValueNet(TrunkConfig()).to(CPU)
    individual = [
        {"heads": [[1, 0]], "score_drop": 900.0, "significant": True},
        {"heads": [[1, 1]], "score_drop": 500.0, "significant": True},
        {"heads": [[3, 0]], "score_drop": 4000.0, "significant": False},
    ]
    sets = SCRIPT.implicated_head_sets(net, individual, top_k=2, implicated_layers={"H1": 2,
                                                                                    "H3": 2})
    sources = [s["source"] for s in sets]
    # Top-k from H4 itself, plus layer 2 once even though H1 and H3 both point at it.
    assert len(sets) == 2
    assert any("top" in s for s in sources)
    assert sum("layer 2" in s for s in sources) == 1
    assert sets[0]["heads"] == [(1, 0), (1, 1)]     # significant only, largest drop first
    assert set(sets[1]["heads"]) == {(2, h) for h in range(net.trunk.config.n_heads)}

    # Nothing significant and nothing localized means nothing to combine.
    assert SCRIPT.implicated_head_sets(
        net, [{"heads": [[0, 0]], "score_drop": 1.0, "significant": False}],
        top_k=2, implicated_layers={"H1": None, "H3": None}) == []


def test_quick_run_end_to_end_writes_every_json_and_figure(quick_run):
    """The whole pipeline on a random checkpoint of each algorithm, both readout paths."""
    algo, out_dir, figures_dir = quick_run["algo"], quick_run["out_dir"], quick_run["figures_dir"]

    for name in HYPOTHESIS_FILES:
        assert os.path.exists(out_dir / name), name
    for name in FIGURE_FILES:
        path = figures_dir / name
        assert os.path.exists(path) and os.path.getsize(path) > 0, name

    summary = _read(out_dir, "interp_summary.json")
    assert summary["quick"] is True
    assert summary["run"]["algo"] == algo
    assert summary["run"]["seed"] == 1
    assert summary["run"]["env_steps"] == 200000        # the final checkpoint, not the first
    expected_readout = "masked action logits (PPO)" if algo == "ppo" else \
        "greedy one-ply afterstate value (TD)"
    assert summary["run"]["decision_readout"] == expected_readout
    assert set(summary["figures"]) >= {"h1_equivariance_over_training", "h1_localization",
                                       "h2_probe_accuracy", "h3_localization",
                                       "h4_head_ablation"}

    text = quick_run["text"]
    assert "H1 equivariance" in text and "H2 probes" in text
    assert "H3 matched pairs" in text and "H4 head ablations" in text
    assert "QUICK MODE" in text


def test_h1_holds_the_declared_structure_over_all_eight_elements(quick_run):
    algo, out_dir = quick_run["algo"], quick_run["out_dir"]
    h1 = _read(out_dir, "h1_equivariance.json")
    assert len(h1["final_checkpoint"]) == 8                     # all 8 D4 elements
    assert len(h1["checkpoints"]) == 2
    assert len(h1["longitudinal"]) == 16                        # 8 elements x 2 checkpoints
    assert {c["env_steps"] for c in h1["checkpoints"]} == {100000, 200000}

    # The identity element is the free plumbing check and must be clean whatever the weights.
    key = "mean_kl" if algo == "ppo" else "mean_abs_value_diff"
    identity = [r for r in h1["final_checkpoint"] if r["element"] == "identity"][0]
    assert identity[key] == pytest.approx(0.0, abs=1e-6)

    localization = h1["localization"]
    assert len(localization["elements"]) == 7                   # identity has nothing to localize
    assert "identity" not in localization["elements"]
    assert len(localization["per_cell"]) == 7 * 16 * 4          # elements x cells x layers
    assert len(localization["by_subset"]) == 7 * 3 * 4          # elements x orbits x layers
    for record in localization["per_cell"]:
        assert np.isfinite(record["recovered_fraction"])


def test_whole_layer_patch_control_is_reported_as_a_control_and_holds(quick_run):
    """The pre-registered correctness control, at both places it appears.

    H3's control must land on exactly 1.0 for either algorithm. H1's must be flat across
    layers for either, and must additionally be exactly 1.0 for the value net, whose metric
    is a difference from the source run's own output. See this module's docstring for why
    the policy KL cannot reach 1.0 here.
    """
    algo, out_dir = quick_run["algo"], quick_run["out_dir"]
    h3 = _read(out_dir, "h3_matched_pairs.json")
    control = h3["whole_layer_control"]
    assert control["passed"] is True
    assert control["is_localization"] is False
    for entry in control["by_suite"]:
        assert entry["recovered_fraction_by_layer"] == pytest.approx(
            [1.0] * len(entry["recovered_fraction_by_layer"]), abs=1e-3)

    h1_control = _read(out_dir, "h1_equivariance.json")["localization"]["control_check"]
    assert h1_control["passed"] is True
    assert h1_control["is_localization"] is False
    for entry in h1_control["by_element"]:
        # Architecturally forced: a whole-layer patch gives the same answer at every layer,
        # which is what makes it carry no localization information.
        assert entry["flat_across_layers"] is True
        if algo == "td":
            assert entry["recovers_one"] is True
            assert entry["recovered_fraction_by_layer"] == pytest.approx([1.0] * 4, abs=1e-3)
        else:
            assert "recovers_one" not in entry


def test_h2_reports_every_declared_feature_and_its_negative_results(quick_run):
    algo, out_dir = quick_run["algo"], quick_run["out_dir"]
    h2 = _read(out_dir, "h2_probes.json")
    from rl2048.interp import probes

    assert h2["features"] == [spec.name for spec in probes.PROBE_SPECS]
    assert "merge_axis_vertical" in h2["features"]
    assert not any("merge_up" in f for f in h2["features"])     # axis level, never direction
    assert len(h2["records"]) == len(probes.PROBE_SPECS) * 4    # every feature, every layer

    for record in h2["records"]:
        assert np.isfinite(record["test_score"])
        assert np.isfinite(record["baseline_score"])
        causal = record["causal"]
        assert np.isfinite(causal["effect"])
        assert np.isfinite(causal["effect_ci95"]).all()
        assert isinstance(causal["validated"], bool)

    # Validated and negative are a partition of the probes: nothing is dropped on the floor.
    assert h2["n_validated"] + len(h2["negative_results"]) == h2["n_probes"]

    merge = [r for r in h2["records"] if r["feature"] == "merge_axis_vertical"][0]
    if algo == "ppo":
        assert merge["causal"]["readout"] == "logit:0"
        assert [s["readout"] for s in merge["causal_secondary"]] == ["logit:1"]
    else:
        assert merge["causal"]["readout"] == "value"
        assert merge["causal"]["readout_fell_back_to_value"] is True
        assert merge["causal_secondary"] == []


def test_h3_reports_the_axis_not_the_direction(quick_run):
    """The primary feature is an axis fact, so every merge suite is labelled by its axis."""
    algo, out_dir = quick_run["algo"], quick_run["out_dir"]
    h3 = _read(out_dir, "h3_matched_pairs.json")
    primary = [s for s in h3["suites"] if s["role"] == "primary"]
    secondary = [s for s in h3["suites"] if s["role"] == "secondary"]

    # A policy net has four separate decisions to watch; a value net has one readout, so the
    # two directions of an axis would give the same number twice and only one is run.
    assert len(primary) == (4 if algo == "ppo" else 2)
    assert {s["axis"] for s in primary} == {"vertical", "horizontal"}
    assert len(secondary) == 1 and secondary[0]["feature"] == "max_tile_in_corner"

    for suite in h3["suites"]:
        assert suite["n_pairs"] == SCRIPT.QUICK_SIZES["pairs"]
        assert np.isfinite(suite["mean_gap"])
        assert len(suite["by_cell"]) == 16 * 4                  # every cell, every layer
        for cell in suite["by_cell"]:
            assert len(cell["recovered_fraction_ci95"]) == 2


def test_h4_sweeps_every_head_and_scores_by_play(quick_run):
    h4 = _read(quick_run["out_dir"], "h4_head_ablation.json")
    config = TrunkConfig()
    individual = [r for r in h4["records"] if len(r["heads"]) == 1]
    assert len(individual) == config.n_layers * config.n_heads
    assert {tuple(r["heads"][0]) for r in individual} == {
        (l, h) for l in range(config.n_layers) for h in range(config.n_heads)}

    # Quick mode is deliberately not the pre-registered seed set, and says so rather than
    # letting a smoke test masquerade as the real 200-game measurement.
    assert h4["is_preregistered_seed_set"] is False
    assert h4["seeds"][0] == SCRIPT.ABLATION_SEED_BASE
    assert h4["n_games"] == SCRIPT.QUICK_SIZES["ablation_games"]

    for record in h4["records"]:
        assert record["n_games"] == h4["n_games"]
        assert np.isfinite(record["score_drop"])
        assert np.isfinite(record["score_drop_ci95"]).all()
        assert record["score_drop"] == pytest.approx(
            record["unablated_mean_score"] - record["mean_score"], rel=1e-9)
        assert isinstance(record["significant"], bool)
        assert record["source"]
    assert set(h4["layers_implicated_by_h1_h3"]) == {"H1", "H3"}


def test_explicit_checkpoint_overrides_the_final_one(tmp_path):
    """Naming a checkpoint studies that one, while H1 still runs over the whole run.

    H1 is longitudinal by pre-registration, so pinning the checkpoint under study must not
    shorten the training history the equivariance metric is tracked over.
    """
    runs_dir, out_dir = tmp_path / "runs", tmp_path / "interp"
    paths = _write_run(runs_dir, "td", 0, steps=(100000, 200000), torch_seed=9)
    _run_main(runs_dir, out_dir, tmp_path / "figures", algo="td", seed=0,
              extra=["--checkpoint", paths[0]])

    summary = _read(out_dir, "interp_summary.json")
    assert summary["run"]["env_steps"] == 100000
    # Recorded against the runs directory, so the record does not name this machine.
    assert summary["run"]["checkpoint"] == f"td_seed0/{os.path.basename(paths[0])}"
    assert len(_read(out_dir, "h1_equivariance.json")["checkpoints"]) == 2


def test_run_uses_the_winner_from_the_eval_file_when_no_run_is_named(tmp_path):
    """End to end through the pre-registered selection rule rather than through --algo.

    The eval file says TD won by a wide margin, and the runner has to study that run rather
    than the first one it finds on disk.
    """
    runs_dir, out_dir = tmp_path / "runs", tmp_path / "interp"
    _write_run(runs_dir, "ppo", 0, steps=(100000,), torch_seed=10)
    _write_run(runs_dir, "td", 2, steps=(100000,), torch_seed=11)

    agents_eval = tmp_path / "agents_eval.json"
    agents_eval.write_text(json.dumps({
        "ppo_seed0": {"algo": "ppo", "seed": 0, "metrics": {"mean_score": 3000.0}},
        "td_seed2": {"algo": "td", "seed": 2, "metrics": {"mean_score": 22000.0}},
    }))

    _run_main(runs_dir, out_dir, tmp_path / "figures", agents_eval=agents_eval)
    summary = _read(out_dir, "interp_summary.json")
    assert (summary["run"]["algo"], summary["run"]["seed"]) == ("td", 2)
    assert "highest mean eval score" in summary["run"]["selection"]
