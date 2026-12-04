"""Tests for results aggregation and the two result scripts' logic.

The claim that matters here is that a number in the report is the number the frozen eval
harness produced. So the recomputed summary is checked field by field against a real
evaluate() call, and pooling across seeds is checked against the concatenation it is meant
to be. The rest is robustness: the report has to run before any agent exists, which is the
state it is being written in.
"""

import importlib.util
import json
import os
import sys

import numpy as np
import pytest

from rl2048 import baselines
from rl2048 import evaluate
from rl2048 import report

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")


def _load_script(name):
    """Import a numbered script by path, since scripts/ is not a package."""
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""),
                                                  os.path.join(SCRIPTS, name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_metrics(scores, max_tiles, moves_mean=100.0):
    scores = np.asarray(scores).tolist()
    max_tiles = np.asarray(max_tiles).tolist()
    return {"scores": scores, "max_tiles": max_tiles, "moves_mean": moves_mean,
            "n_games": len(scores)}


def test_summary_reproduces_the_frozen_eval_harness():
    """Recomputing from the per-game arrays gives back exactly what evaluate() reported."""
    metrics = evaluate.evaluate(baselines.random_legal, seeds=range(40))
    summary = report.summarize_scores(metrics["scores"], metrics["max_tiles"],
                                      moves_mean=metrics["moves_mean"])

    assert summary["n_games"] == metrics["n_games"]
    assert summary["mean_score"] == pytest.approx(metrics["mean_score"])
    assert summary["mean_score_ci95"] == pytest.approx(metrics["mean_score_ci95"])
    assert summary["median_score"] == pytest.approx(metrics["median_score"])
    assert summary["iqr_score"] == pytest.approx(metrics["iqr_score"])
    assert summary["p_reach_1024"] == pytest.approx(metrics["p_reach_1024"])
    assert summary["p_reach_2048"] == pytest.approx(metrics["p_reach_2048"])
    assert summary["p_reach_1024_ci95"] == pytest.approx(metrics["p_reach_1024_ci95"])
    assert summary["p_reach_2048_ci95"] == pytest.approx(metrics["p_reach_2048_ci95"])
    assert summary["max_tile_histogram"] == {int(k): v for k, v in metrics["max_tile_histogram"].items()}


def test_reach_probabilities_count_the_right_tiles():
    scores = [0] * 5
    summary = report.summarize_scores(scores, [512, 1024, 2048, 4096, 64])
    assert summary["p_reach_1024"] == pytest.approx(3 / 5)   # 1024, 2048 and 4096
    assert summary["p_reach_2048"] == pytest.approx(2 / 5)   # 2048 and 4096


def test_pooling_is_the_concatenation_of_the_seeds():
    """Pooled numbers come from the raw games, not from averaging per-seed summaries."""
    rng = np.random.Generator(np.random.PCG64(0))
    entries = []
    for i in range(3):
        scores = rng.integers(100, 5000, size=50)
        tiles = rng.choice([128, 256, 1024, 2048], size=50)
        entries.append(_fake_metrics(scores, tiles, moves_mean=100.0 + i))

    pooled = report._pool(entries)
    all_scores = np.concatenate([e["scores"] for e in entries])
    all_tiles = np.concatenate([e["max_tiles"] for e in entries])
    expected = report.summarize_scores(all_scores, all_tiles)

    assert pooled["n_games"] == 150
    assert pooled["n_seeds"] == 3
    assert pooled["mean_score"] == pytest.approx(expected["mean_score"])
    assert pooled["median_score"] == pytest.approx(expected["median_score"])
    assert pooled["p_reach_2048"] == pytest.approx(expected["p_reach_2048"])
    assert pooled["mean_score_ci95"] == pytest.approx(expected["mean_score_ci95"])
    # Equal game counts per seed, so pooled moves are the plain mean of the per-seed means.
    assert pooled["moves_mean"] == pytest.approx(101.0)


def test_comparison_table_groups_by_algorithm_and_seed():
    rng = np.random.Generator(np.random.PCG64(1))
    agent_evals = {}
    for algo in ("ppo", "td"):
        for seed in (0, 1):
            agent_evals[f"{algo}_seed{seed}"] = {
                "algo": algo, "seed": seed, "env_steps": 5000000,
                "metrics": _fake_metrics(rng.integers(0, 9000, size=20),
                                         rng.choice([256, 1024], size=20)),
            }
    baselines_json = {"random": _fake_metrics(rng.integers(0, 2000, size=20),
                                              rng.choice([64, 128], size=20))}

    tidy = report.comparison_table(baselines_json, agent_evals)
    assert set(tidy["baselines"]) == {"random"}
    assert set(tidy["agents"]) == {"ppo", "td"}
    for algo in ("ppo", "td"):
        assert set(tidy["agents"][algo]["per_seed"]) == {"0", "1"}
        assert tidy["agents"][algo]["pooled"]["n_games"] == 40
        assert tidy["agents"][algo]["env_steps"]["0"] == 5000000

    text = report.format_table(tidy)
    assert "ppo pooled" in text and "td pooled" in text and "random" in text
    assert "No agent evaluations" not in text


def test_hierarchical_bootstrap_is_deterministic_and_seed_aware():
    """The supplementary CI resamples seeds, so seed-level spread must widen it."""
    rng = np.random.Generator(np.random.PCG64(4))
    # Three seeds with the same within-seed noise but very different means.
    spread = [rng.normal(mu, 50, size=200) for mu in (1000, 3000, 5000)]
    tight = [rng.normal(3000, 50, size=200) for _ in range(3)]

    lo1, hi1 = report.hierarchical_bootstrap_ci(spread, resamples=2000)
    lo2, hi2 = report.hierarchical_bootstrap_ci(spread, resamples=2000)
    assert (lo1, hi1) == (lo2, hi2)  # fixed resample seed, same interval every time

    lo_t, hi_t = report.hierarchical_bootstrap_ci(tight, resamples=2000)
    assert (hi1 - lo1) > 5 * (hi_t - lo_t)

    # And the seed-aware interval is wider than the game-level pooled bootstrap, which is
    # the understatement the deviations entry exists to correct.
    pooled = report.summarize_scores(np.concatenate(spread), np.zeros(600, dtype=int))
    plo, phi = pooled["mean_score_ci95"]
    assert (hi1 - lo1) > 3 * (phi - plo)

    with pytest.raises(ValueError):
        report.hierarchical_bootstrap_ci([spread[0]])


def test_difference_bootstrap_separates_a_real_gap_from_a_tie():
    """The contrast interval must catch a gap that matters and refuse one that does not."""
    rng = np.random.Generator(np.random.PCG64(11))
    a = rng.normal(30000, 8000, size=1000)
    tie = rng.normal(30000, 8000, size=1000)
    below = rng.normal(20000, 8000, size=1000)

    same = report.difference_bootstrap_ci(a, tie, resamples=2000)
    assert not same["excludes_zero"]
    assert same["difference_ci95"][0] < 0 < same["difference_ci95"][1]

    gap = report.difference_bootstrap_ci(a, below, resamples=2000)
    assert gap["excludes_zero"]
    assert gap["difference"] == pytest.approx(a.mean() - below.mean())
    assert gap["difference_ci95"][0] > 0
    assert (gap["n_a"], gap["n_b"]) == (1000, 1000)

    # Fixed resample seed: the same inputs give the same interval every time, and the
    # difference is antisymmetric in the order of its arguments.
    assert report.difference_bootstrap_ci(a, below, resamples=2000) == gap
    flipped = report.difference_bootstrap_ci(below, a, resamples=2000)
    assert flipped["difference"] == pytest.approx(-gap["difference"])


def test_baseline_contrast_script_contrasts_every_baseline(tmp_path, monkeypatch):
    """Script 12 contrasts each algorithm's pooled games and the winning run selected by
    the frozen rule against every scripted baseline, from committed artifacts alone."""
    module = _load_script("12_baseline_contrasts.py")
    rng = np.random.Generator(np.random.PCG64(12))
    agent_evals = {
        "td_seed0": {"algo": "td", "seed": 0,
                     "metrics": _fake_metrics(rng.integers(0, 30000, size=50),
                                              rng.choice([1024, 2048], size=50))},
        "td_seed1": {"algo": "td", "seed": 1,
                     "metrics": _fake_metrics(rng.integers(40000, 60000, size=50),
                                              rng.choice([2048, 4096], size=50))},
    }
    baselines_json = {"random": _fake_metrics(rng.integers(0, 2000, size=50),
                                              rng.choice([64, 128], size=50))}
    (tmp_path / "agents_eval.json").write_text(json.dumps(agent_evals))
    (tmp_path / "baselines.json").write_text(json.dumps(baselines_json))

    name, scores = module.winning_run(agent_evals)
    assert name == "td_seed1"  # the frozen selection rule, highest mean eval score
    assert len(scores) == 50
    assert len(module.pooled_scores(agent_evals)["td"]) == 100

    out = tmp_path / "baseline_contrasts.json"
    monkeypatch.setattr(sys, "argv", ["12_baseline_contrasts.py",
                                      "--agents", str(tmp_path / "agents_eval.json"),
                                      "--baselines", str(tmp_path / "baselines.json"),
                                      "--out", str(out)])
    module.main()
    written = json.loads(out.read_text())
    assert written["winning_run"] == "td_seed1"
    assert set(written["contrasts"]) == {"td", "td_seed1"}
    assert written["contrasts"]["td_seed1"]["random"]["excludes_zero"]
    assert "not pre-registered" in written["note"]


def test_sampled_evals_are_reported_alongside_but_kept_separate():
    """The supplementary PPO sampled eval appears in the table, labeled, and lands under
    its own key in the tidy dict so it can never be read as pre-registered."""
    rng = np.random.Generator(np.random.PCG64(5))
    agent_evals, sampled_evals = {}, {}
    for seed in (0, 1):
        agent_evals[f"ppo_seed{seed}"] = {
            "algo": "ppo", "seed": seed, "env_steps": 100,
            "metrics": _fake_metrics(rng.integers(0, 5000, size=20),
                                     rng.choice([256, 512], size=20))}
        sampled_evals[f"ppo_seed{seed}"] = {
            "algo": "ppo", "seed": seed, "env_steps": 100, "selection": "sampled",
            "metrics": _fake_metrics(rng.integers(0, 6000, size=20),
                                     rng.choice([256, 1024], size=20))}

    tidy = report.comparison_table({}, agent_evals, sampled_evals)
    assert set(tidy["agents"]) == {"ppo"}
    assert set(tidy["agents_sampled"]) == {"ppo"}
    assert tidy["agents_sampled"]["ppo"]["pooled"]["n_games"] == 40
    assert "hierarchical_ci95" in tidy["agents"]["ppo"]
    assert "hierarchical_ci95" in tidy["agents_sampled"]["ppo"]

    text = report.format_table(tidy)
    assert "ppo sampled seed 0" in text and "ppo sampled pooled" in text
    assert "Supplementary seed-aware 95% CIs" in text
    assert "training-style action sampling" in text

    # Without a sampled file nothing about it appears.
    plain = report.format_table(report.comparison_table({}, agent_evals))
    assert "sampled" not in plain.split("Supplementary")[0]


def test_report_runs_with_baselines_only(tmp_path):
    """The state the project is actually in: baselines exist, no agents, no logs."""
    rng = np.random.Generator(np.random.PCG64(2))
    baselines_path = tmp_path / "baselines.json"
    baselines_path.write_text(json.dumps({
        "random": _fake_metrics(rng.integers(0, 2000, size=30), rng.choice([64, 128], size=30)),
        "greedy_merge": _fake_metrics(rng.integers(0, 4000, size=30), rng.choice([128, 256], size=30)),
    }))

    tidy, text, figures = report.write_report(
        baselines_path=str(baselines_path),
        agents_path=str(tmp_path / "missing_agents.json"),
        logs_dir=str(tmp_path / "no_logs"),
        out_dir=str(tmp_path / "out"),
    )

    assert tidy["agents"] == {}
    assert set(tidy["baselines"]) == {"random", "greedy_merge"}
    assert "No agent evaluations found" in text
    assert tidy["sources"]["n_agent_runs"] == 0
    # No training logs means no learning-curve figure, and that is not an error.
    assert "learning_curves" not in figures
    for path in figures.values():
        assert os.path.exists(path)
    assert os.path.exists(tmp_path / "out" / "comparison.json")


def test_report_writes_every_figure_when_everything_exists(tmp_path):
    rng = np.random.Generator(np.random.PCG64(3))
    (tmp_path / "logs").mkdir()
    for algo in ("ppo", "td"):
        for seed in (0, 1):
            lines = [json.dumps({"env_steps": s, "mean_score_recent_completed_games": float(s) / 100})
                     for s in range(10000, 100000, 10000)]
            (tmp_path / "logs" / f"{algo}_seed{seed}.jsonl").write_text("\n".join(lines) + "\n")

    baselines_path = tmp_path / "baselines.json"
    baselines_path.write_text(json.dumps(
        {"random": _fake_metrics(rng.integers(0, 2000, size=30), rng.choice([64, 128], size=30))}))
    agents_path = tmp_path / "agents.json"
    agents_path.write_text(json.dumps({
        "ppo_seed0": {"algo": "ppo", "seed": 0, "env_steps": 90000,
                      "metrics": _fake_metrics(rng.integers(0, 9000, size=30),
                                               rng.choice([256, 1024], size=30))}}))

    tidy, text, figures = report.write_report(
        baselines_path=str(baselines_path), agents_path=str(agents_path),
        logs_dir=str(tmp_path / "logs"), out_dir=str(tmp_path / "out"))

    assert set(figures) == {"learning_curves", "max_tile_histograms", "agent_comparison"}
    for path in figures.values():
        assert os.path.exists(path) and os.path.getsize(path) > 0
    assert tidy["sources"]["training_logs"] == ["ppo_seed0", "ppo_seed1", "td_seed0", "td_seed1"]

    written = json.loads((tmp_path / "out" / "comparison.json").read_text())
    assert written["agents"]["ppo"]["pooled"]["n_games"] == 30


def test_load_training_logs_parses_names_and_skips_strays(tmp_path):
    (tmp_path / "ppo_seed2.jsonl").write_text('{"env_steps": 1, "mean_score_recent_completed_games": 5}\n')
    (tmp_path / "notes.txt").write_text("ignore me")
    (tmp_path / "empty_seed0.jsonl").write_text("")
    logs = report.load_training_logs(str(tmp_path))
    assert list(logs) == [("ppo", 2)]
    assert report.load_training_logs(str(tmp_path / "nope")) == {}


def test_load_training_logs_drops_records_superseded_by_a_resume(tmp_path):
    """A resume reloads an older checkpoint, so the log steps backward; the records the
    resumed run redid must not appear, and the result is strictly increasing."""
    lines = [
        {"env_steps": 100, "mean_score_recent_completed_games": 1},
        {"env_steps": 200, "mean_score_recent_completed_games": 2},
        {"env_steps": 300, "mean_score_recent_completed_games": 3},
        # killed here; resumed from a checkpoint at step 150
        {"env_steps": 200, "mean_score_recent_completed_games": 4},
        {"env_steps": 300, "mean_score_recent_completed_games": 5},
        {"env_steps": 400, "mean_score_recent_completed_games": 6},
    ]
    (tmp_path / "td_seed0.jsonl").write_text("\n".join(json.dumps(l) for l in lines) + "\n")
    records = report.load_training_logs(str(tmp_path))[("td", 0)]
    steps = [r["env_steps"] for r in records]
    scores = [r["mean_score_recent_completed_games"] for r in records]
    assert steps == [100, 200, 300, 400]
    assert scores == [1, 4, 5, 6]  # the post-resume segment wins at 200 and 300
    assert all(a < b for a, b in zip(steps, steps[1:]))


def _log_record(steps, score, length, **extra):
    return dict({"env_steps": steps, "mean_score_recent_completed_games": score,
                 "mean_episode_length": length}, **extra)


def test_refill_mask_catches_a_restart_that_leaves_no_backward_step():
    """Most restarts here do not step the counter backward, so the mask has to see them by
    their mechanical signature: a window of truncated games, i.e. a collapsed episode
    length. The span dropped is one parallel episode's worth of env steps."""
    records = [_log_record(1000 * i, 900.0, 100.0) for i in range(1, 5)]
    # Restart at 5000: same weights, but every env is fresh, so only short games are in the
    # window. n_envs=10 and a pre-restart length of 100 means a 1000-step refill span.
    records += [_log_record(5000, 90.0, 12.0), _log_record(5500, 300.0, 40.0),
                _log_record(6100, 910.0, 101.0), _log_record(7000, 950.0, 104.0)]
    kept = report.drop_refilling_window(records, n_envs=10)
    assert [r["env_steps"] for r in kept] == [1000, 2000, 3000, 4000, 6100, 7000]
    assert all(r["mean_score_recent_completed_games"] > 800 for r in kept)


def test_refill_mask_leaves_an_uninterrupted_run_alone():
    """No restart, nothing dropped, including the early records where the run is genuinely
    bad rather than mismeasured."""
    records = [_log_record(1000 * i, 100.0 * i, 20.0 * i) for i in range(1, 8)]
    assert report.drop_refilling_window(records, n_envs=10) == records


def test_refill_mask_is_bounded_so_a_real_regression_stays_visible():
    """The span is fixed at the restart instead of waiting for a recovery, so a genuine
    collapse that never recovers comes back onto the figure after one span."""
    records = [_log_record(1000 * i, 900.0, 100.0) for i in range(1, 4)]
    records += [_log_record(3000 + 500 * i, 90.0, 10.0) for i in range(1, 6)]
    kept = report.drop_refilling_window(records, n_envs=10)
    assert [r["env_steps"] for r in kept] == [1000, 2000, 3000, 4500, 5000, 5500]
    assert kept[-1]["mean_score_recent_completed_games"] == 90.0


def test_learning_curve_figure_can_be_drawn_as_logged(tmp_path):
    """The mask is a display rule, so the unmasked figure stays one argument away."""
    logs = {("td", 0): [_log_record(1000 * i, 900.0, 100.0) for i in range(1, 4)]
                       + [_log_record(4000, 90.0, 10.0), _log_record(9000, 920.0, 102.0)]}
    masked = report.plot_learning_curves(logs, str(tmp_path / "masked.png"))
    as_logged = report.plot_learning_curves(logs, str(tmp_path / "as_logged.png"),
                                            mask_refills=False)
    assert os.path.exists(masked) and os.path.exists(as_logged)


def test_pooled_curve_interpolates_onto_a_shared_grid():
    a = (np.array([0.0, 100.0, 200.0]), np.array([0.0, 10.0, 20.0]))
    b = (np.array([50.0, 150.0, 250.0]), np.array([5.0, 15.0, 25.0]))
    grid, pooled = report._pooled_curve([a, b], n_grid=3)
    assert grid[0] == 50.0 and grid[-1] == 200.0
    assert np.isfinite(pooled).all()
    # Both runs are the same line, value = step / 10, so the pooled curve is too.
    assert pooled == pytest.approx(grid / 10.0)


def test_eval_script_picks_the_final_checkpoint_of_every_run(tmp_path):
    """Checkpoint selection in scripts/05: the highest env step of each run, never latest.pt."""
    script = _load_script("05_eval_agents.py")
    for algo, seed, steps in [("ppo", 0, [100000, 2000000, 500000]), ("td", 1, [300000])]:
        run = tmp_path / f"{algo}_seed{seed}"
        run.mkdir()
        for step in steps:
            (run / f"ckpt_{step:012d}.pt").write_text("x")
        (run / "latest.pt").write_text("x")
    (tmp_path / "not_a_run").mkdir()

    runs = script.find_runs(str(tmp_path))
    assert [(algo, seed) for algo, seed, _ in runs] == [("ppo", 0), ("td", 1)]

    final = script.final_checkpoint(runs[0][2])
    assert script.env_steps_of(final) == 2000000
    assert "latest" not in final
    assert script.env_steps_of(script.final_checkpoint(runs[1][2])) == 300000
    assert list(script.EVAL_SEEDS) == list(range(1000))
    assert set(script.POLICY_LOADERS) == {"ppo", "td"}


def test_report_script_imports_cleanly():
    module = _load_script("06_make_report.py")
    assert hasattr(module, "main")


def test_derived_aggregates_script(tmp_path):
    """Script 11 derives milestones from logs exactly as the report loader sees them."""
    module = _load_script("11_derive_interp_aggregates.py")
    lines = [json.dumps({"env_steps": s, "mean_score_recent_completed_games": s / 1000})
             for s in range(1_000_000, 51_000_000, 1_000_000)]
    (tmp_path / "td_seed0.jsonl").write_text("\n".join(lines) + "\n")

    milestones = module.training_milestones(str(tmp_path))
    entry = milestones["td_seed0"]
    assert entry["at_5000000"]["env_steps"] == 5_000_000
    assert entry["at_5000000"]["rolling_mean_score"] == pytest.approx(5000.0)
    assert entry["at_end"]["env_steps"] == 50_000_000
    assert entry["at_end"]["rolling_mean_score"] == pytest.approx(50000.0)


def test_cell_localization_separates_the_average_from_the_single_best_record():
    """The write-up quotes a per-cell ceiling averaged over group elements, which is not
    the largest single (element, cell) recovery; script 11 has to report both."""
    module = _load_script("11_derive_interp_aggregates.py")
    per_cell = [
        # One cell that recovers a lot under one element and nothing under the others.
        {"element": "rotate_90", "layer": 0, "position": 5, "recovered_fraction": 0.9},
        {"element": "rotate_180", "layer": 0, "position": 5, "recovered_fraction": 0.0},
        # One cell that is consistently middling, so it wins on the average.
        {"element": "rotate_90", "layer": 0, "position": 6, "recovered_fraction": 0.5},
        {"element": "rotate_180", "layer": 0, "position": 6, "recovered_fraction": 0.5},
    ]
    out = module.h1_cell_localization({"localization": {"per_cell": per_cell}})
    assert out["max_over_cells_of_mean_over_elements"] == pytest.approx(0.5)
    assert out["max_cell"] == {"layer": 0, "position": 6}
    assert out["max_single_element_cell"]["position"] == 5
    assert out["max_single_element_cell"]["recovered_fraction"] == pytest.approx(0.9)
    assert out["n_cells"] == 2


def test_h1_localization_figure_redraws_from_the_committed_record_file(tmp_path):
    """The one interpretability figure that needs no checkpoint, so it has to be drawable
    from the record file alone, on a colour scale that spans the data it holds."""
    from rl2048.interp import figures

    module = _load_script("11_derive_interp_aggregates.py")
    h1 = {"localization": {"per_cell": [
        {"element": el, "layer": layer, "position": pos, "recovered_fraction": value}
        for el, value in (("rotate_90", 0.30), ("flip_vertical", 0.05))
        for layer in (0, 1) for pos, value in [(0, value), (1, value / 2)]]}}

    path = module.redraw_h1_localization(h1, str(tmp_path))
    assert os.path.exists(path) and path.endswith("h1_localization.png")

    # vmax=None scales to the data and says so; the default keeps the full-range scale.
    panels = {"rotate_90": h1["localization"]["per_cell"][:4]}
    scaled = figures.plot_localization_heatmap(panels, str(tmp_path / "scaled.png"), "t",
                                               vmax=None)
    fixed = figures.plot_localization_heatmap(panels, str(tmp_path / "fixed.png"), "t")
    assert os.path.getsize(scaled) != os.path.getsize(fixed)


def test_passing_probes_are_split_by_whether_they_decode():
    """A probe can clear the pre-registered causal bar while decoding no better than a
    feature-blind predictor, so script 11 has to separate the two kinds of pass."""
    module = _load_script("11_derive_interp_aggregates.py")

    def record(feature, layer, test, baseline, validated=True, as_predicted=True):
        return {"feature": feature, "layer": layer, "metric": "accuracy",
                "test_score": test, "baseline_score": baseline,
                "causal": {"validated": validated, "direction_as_predicted": as_predicted}}

    h2 = {"records": [
        record("merge_axis_horizontal", 0, 0.69, 0.46),          # passes and decodes
        record("merge_axis_vertical", 2, 0.45, 0.56),            # passes, does not decode
        record("empty_count", 0, 0.99, 0.0, as_predicted=False),  # decodes, steers backwards
        record("row_monotonicity", 1, 0.40, 0.0, validated=False),  # CI includes zero
    ]}
    out = module.h2_decoding_of_passing_probes(h2)
    assert out["n_passing"] == 2
    assert out["n_passing_above_baseline"] == 1
    assert [r["feature"] for r in out["passing_below_baseline"]] == ["merge_axis_vertical"]
