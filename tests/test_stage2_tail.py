"""Tests for rl2048.stage2.tail, the statistics every stage-2 arm is reduced with.

Post-registration code, tested to the same bar as the rest of the repository. Nothing here
touches a stage-1 artifact.

Two arms are only comparable if one module turns their games into numbers, so this file
owns that module: the tail ladder it reports, and the shape of a contrast, which is one
interval on the difference and never two single-arm intervals side by side.
"""

import numpy as np
import pytest

from rl2048.stage2 import tail


def test_statistics_report_the_whole_tail_ladder():
    max_tiles = np.array([1024] * 90 + [2048] * 6 + [4096] * 3 + [8192] * 1)
    scores = np.arange(100, dtype=np.float64) * 100
    stats = tail.statistics(scores, max_tiles)
    assert stats["p_reach_2048"] == pytest.approx(0.10)
    assert stats["p_reach_4096"] == pytest.approx(0.04)
    assert stats["p_reach_8192"] == pytest.approx(0.01)
    assert stats["p_reach_16384"] == pytest.approx(0.0)
    assert stats["max_tile_histogram"][1024] == 90
    assert stats["score_p90"] == pytest.approx(np.percentile(scores, 90))
    assert stats["score_p99"] == pytest.approx(np.percentile(scores, 99))
    assert stats["mean_score"] == pytest.approx(scores.mean())
    assert stats["median_score"] == pytest.approx(np.median(scores))
    assert stats["n_games"] == 100


def test_contrast_reports_a_difference_interval_not_two_intervals():
    rng = np.random.Generator(np.random.PCG64(0))
    a_tiles = np.where(rng.random(2000) < 0.30, 2048, 1024)
    b_tiles = np.where(rng.random(2000) < 0.10, 2048, 1024)
    a_scores = rng.normal(12000, 3000, 2000)
    b_scores = rng.normal(10000, 3000, 2000)

    result = tail.contrast(a_scores, a_tiles, b_scores, b_tiles, resamples=1000)
    row = result["p_reach_2048"]
    assert set(row) == {"arm", "control", "difference", "difference_ci95", "excludes_zero"}
    assert row["difference"] == pytest.approx(row["arm"] - row["control"])
    lo, hi = row["difference_ci95"]
    assert lo < row["difference"] < hi
    assert lo > 0 and row["excludes_zero"]        # a 20 point gap on 2000 games each
    assert result["n_games"] == {"arm": 2000, "control": 2000}


def test_contrast_covers_zero_when_the_arms_are_the_same():
    rng = np.random.Generator(np.random.PCG64(1))
    tiles = np.where(rng.random(4000) < 0.2, 2048, 1024)
    scores = rng.normal(10000, 3000, 4000)
    result = tail.contrast(scores[:2000], tiles[:2000], scores[2000:], tiles[2000:],
                           resamples=1000)
    for name in tail.STAT_NAMES:
        lo, hi = result[name]["difference_ci95"]
        assert lo <= result[name]["difference"] <= hi
    assert not result["p_reach_2048"]["excludes_zero"]


def test_contrast_is_deterministic():
    rng = np.random.Generator(np.random.PCG64(2))
    tiles = np.where(rng.random(500) < 0.2, 2048, 1024)
    scores = rng.normal(10000, 3000, 500)
    first = tail.contrast(scores, tiles, scores, tiles, resamples=500)
    second = tail.contrast(scores, tiles, scores, tiles, resamples=500)
    assert first["mean_score"]["difference_ci95"] == second["mean_score"]["difference_ci95"]
