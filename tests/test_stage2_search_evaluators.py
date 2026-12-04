"""Tests for the stage-2 runner in scripts/20_stage2_search_evaluators.py.

The runner is aggregation on top of the frozen harness, so what is checked here is what
aggregation can get wrong: which games two arms of different length are compared over,
whether the reach probabilities count the right tiles, whether the depth-1 identity check
can actually fail, and whether an arm file written by one process merges into another
process's file without either arm changing.
"""

import importlib.util
import json
import os

import numpy as np
import pytest

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""),
                                                  os.path.join(SCRIPTS, name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SCRIPT = _load_script("20_stage2_search_evaluators.py")


def make_entry(scores, max_tiles, n_games=None, depth=2, evaluator="learned"):
    scores = list(scores)
    n = n_games or len(scores)
    return {
        "evaluator": evaluator,
        "depth": depth,
        "n_games": n,
        "seed_range": [SCRIPT.SEED_START, SCRIPT.SEED_START + n - 1],
        "metrics": {"scores": scores, "max_tiles": list(max_tiles),
                    "mean_score": float(np.mean(scores)),
                    "median_score": float(np.median(scores)),
                    "mean_score_ci95": [float(np.mean(scores)) - 1.0,
                                        float(np.mean(scores)) + 1.0]},
        "reach": SCRIPT.reach_metrics(max_tiles),
        "compute": {"milliseconds_per_move": 1.0},
        "n_games_stored": len(scores),
    }


def test_reach_metrics_count_the_right_thresholds():
    tiles = [1024, 2048, 2048, 4096, 8192]
    out = SCRIPT.reach_metrics(tiles)
    assert out["p_reach_2048"] == pytest.approx(4 / 5)
    assert out["p_reach_4096"] == pytest.approx(2 / 5)
    assert out["p_reach_8192"] == pytest.approx(1 / 5)
    assert out["max_tile_reached"] == 8192
    for key in ("p_reach_2048", "p_reach_4096", "p_reach_8192"):
        lo, hi = out[key + "_ci95"]
        assert lo <= out[key] <= hi


def test_reach_metrics_handle_a_game_that_never_scored():
    out = SCRIPT.reach_metrics([0, 0])
    assert out["p_reach_2048"] == 0.0
    assert out["max_tile_reached"] == 0


def test_contrast_uses_only_the_seeds_both_arms_played():
    long_arm = make_entry(list(range(100)), [1024] * 100)
    short_arm = make_entry([0] * 10, [1024] * 10)
    row = SCRIPT.contrast(long_arm, short_arm)
    assert row["n_common_seeds"] == 10
    assert row["mean_a"] == pytest.approx(np.mean(range(10)))
    assert row["mean_b"] == 0.0
    assert row["n_a"] == row["n_b"] == 10


def test_contrast_interval_brackets_the_point_estimate():
    rng = np.random.default_rng(0)
    a = make_entry(rng.normal(30000, 5000, 400), [2048] * 400)
    b = make_entry(rng.normal(20000, 5000, 400), [2048] * 400)
    row = SCRIPT.contrast(a, b)
    lo, hi = row["difference_ci95"]
    assert lo < row["difference"] < hi
    assert row["excludes_zero"]
    plo, phi = row["paired_supplementary"]["difference_ci95"]
    assert plo < row["difference"] < phi


def test_depth_one_check_passes_only_on_identical_games():
    scores = list(range(50))
    tiles = [2048] * 50
    arms = {"learned_d1": make_entry(scores, tiles),
            SCRIPT.STAGE1_ARM: make_entry(scores, tiles)}
    check = SCRIPT.depth_one_check(arms)
    assert check["games_with_identical_score"] == 50
    assert check["fraction_identical"] == 1.0
    assert check["mean_difference"] == 0.0

    disagreeing = list(scores)
    disagreeing[7] += 1
    arms[SCRIPT.STAGE1_ARM] = make_entry(disagreeing, tiles)
    check = SCRIPT.depth_one_check(arms)
    assert check["games_with_identical_score"] == 49
    assert check["mean_difference"] != 0.0


def test_depth_one_check_is_absent_without_both_arms():
    assert SCRIPT.depth_one_check({"learned_d1": make_entry([1], [1024])}) is None


def test_build_contrasts_covers_matched_depth_and_search_gain():
    arms = {}
    for kind in ("learned", "handcrafted"):
        for depth in (1, 2, 3):
            arms[f"{kind}_d{depth}"] = make_entry([1000 * depth] * 20, [2048] * 20,
                                                  depth=depth, evaluator=kind)
    contrasts = SCRIPT.build_contrasts(arms)
    assert set(contrasts["matched_depth"]) == {"1", "2", "3"}
    assert set(contrasts["search_gain_learned"]) == {"2", "3"}
    assert contrasts["search_gain_learned"]["3"]["difference"] == pytest.approx(2000.0)
    assert contrasts["matched_depth"]["2"]["difference"] == pytest.approx(0.0)


def test_build_contrasts_skips_a_depth_with_only_one_evaluator():
    arms = {"learned_d2": make_entry([1] * 5, [1024] * 5, depth=2)}
    assert SCRIPT.build_contrasts(arms)["matched_depth"] == {}


def test_coverage_note_names_the_arms_that_were_never_run():
    """An arm absent from the file must be reported absent, not silently omitted."""
    arms = {f"{kind}_d{d}": make_entry([1] * 1000, [1024] * 1000, depth=d, evaluator=kind)
            for kind in ("handcrafted", "learned") for d in (1, 2)}
    note = SCRIPT.depth_coverage_note(arms)
    assert "handcrafted_d3" in note and "learned_d3" in note
    assert "no claim about them is made" in note


def test_coverage_note_states_the_thin_arms_and_their_game_counts():
    arms = {"handcrafted_d1": make_entry([1] * 1000, [1024] * 1000, depth=1,
                                         evaluator="handcrafted"),
            "learned_d1": make_entry([1] * 1000, [1024] * 1000, depth=1),
            "learned_d2": make_entry([1] * 40, [1024] * 40, depth=2)}
    note = SCRIPT.depth_coverage_note(arms)
    assert "learned_d2 on 40 games" in note
    assert "1,000 games" in note


def test_coverage_note_is_empty_when_every_arm_ran_at_full_length():
    arms = {f"{kind}_d{d}": make_entry([1] * 500, [1024] * 500, depth=d, evaluator=kind)
            for kind in ("handcrafted", "learned") for d in (1, 2, 3)}
    assert SCRIPT.depth_coverage_note(arms) == ""


def test_parse_arm_games_overrides_only_the_named_arm():
    games = SCRIPT.parse_arm_games(["learned_d3=30"], 1000)
    assert games["learned_d3"] == 30
    assert games["learned_d2"] == 1000
    with pytest.raises(SystemExit):
        SCRIPT.parse_arm_games(["nonsense=5"], 1000)


def test_report_only_merges_arm_files_without_changing_them(tmp_path, monkeypatch):
    """The chains write separate files; merging must not alter a stored arm."""
    left = {"arms": {"learned_d2": make_entry([100] * 8, [1024] * 8, depth=2)}}
    right = {"arms": {"handcrafted_d2": make_entry([50] * 8, [1024] * 8, depth=2,
                                                   evaluator="handcrafted")}}
    left_path, right_path = tmp_path / "left.json", tmp_path / "right.json"
    out, contrasts, figure = (tmp_path / "all.json", tmp_path / "c.json", tmp_path / "f.png")
    markdown = tmp_path / "section.md"
    left_path.write_text(json.dumps(left, default=SCRIPT._json_default))
    right_path.write_text(json.dumps(right, default=SCRIPT._json_default))

    # --markdown is passed explicitly: its default is the committed stage-2 section, and a
    # test that leaves it at the default overwrites that file with these fixture numbers.
    monkeypatch.setattr("sys.argv", [
        "20_stage2_search_evaluators.py", "--report-only",
        "--merge", str(left_path), "--merge", str(right_path),
        "--out", str(out), "--contrasts-out", str(contrasts), "--figure", str(figure),
        "--markdown", str(markdown)])
    SCRIPT.main()

    merged = json.loads(out.read_text())["arms"]
    assert set(merged) == {"learned_d2", "handcrafted_d2"}
    assert merged["learned_d2"]["metrics"]["scores"] == left["arms"]["learned_d2"]["metrics"]["scores"]
    row = json.loads(contrasts.read_text())["matched_depth"]["2"]
    assert row["difference"] == pytest.approx(50.0)
    assert figure.exists()
    assert markdown.exists()
