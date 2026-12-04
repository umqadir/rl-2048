"""Tail statistics and difference intervals for the stage-2 arms.

Post-registration. Every number these functions produce comes from games played on fresh
spawn seeds 3000-3999.

The effect under test is tail play, so the tail is reported explicitly: the reach ladder
P(>=2048), P(>=4096), P(>=8192), P(>=16384), the full max-tile histogram, and the 90th and
99th score percentiles. Mean and median are context, not the result: a policy that reaches
2048 twice as often can carry the same mean as one that does not.

Comparisons carry an interval on the difference. Two single-arm intervals eyeballed against
each other are not a test of the gap between them, so `contrast` bootstraps the arm-minus-
control difference of every statistic directly. The resampling is the two-sample percentile
bootstrap the repository already uses (rl2048.report.difference_bootstrap_ci): each
replicate resamples the two arms' game arrays independently, with the harness's resample
count and fixed seed, so a contrast recomputes bit for bit. Every statistic in one
replicate is computed from the same pair of resampled arrays, so the reported intervals are
mutually consistent within a replicate.

A game contributes a (score, max_tile) pair, and both arms' games are resampled at the game
level, which is the unit the evaluation harness randomizes. Pooling two training seeds into
one array treats seed as part of the arm; the per-seed values are reported alongside every
pooled number so a contrast driven by a single seed is visible.
"""

import numpy as np

from ..evaluate import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED

# The rungs of the tail ladder, as tile face values.
REACH_TILES = (2048, 4096, 8192, 16384)

# Score percentiles reported alongside the mean and median.
SCORE_PERCENTILES = (90, 99)

# Replicates computed per vectorized chunk. Only a memory knob: the resample stream is
# drawn in a fixed order, so the result does not depend on it.
_CHUNK = 500


def _stat_names():
    """Ordered names of the statistics `statistics` and `contrast` report."""
    names = [f"p_reach_{t}" for t in REACH_TILES]
    names += [f"score_p{p}" for p in SCORE_PERCENTILES]
    names += ["mean_score", "median_score"]
    return names


STAT_NAMES = tuple(_stat_names())


def _reach_matrix(max_tiles):
    """(n_games, n_rungs) float indicators of reaching each rung of the tail ladder."""
    return np.stack([(max_tiles >= t).astype(np.float64) for t in REACH_TILES], axis=1)


def _stats_from_draw(score_draw, reach_draw):
    """Reduce one chunk of resampled games to the statistic values.

    score_draw is (chunk, n_games) float64 and reach_draw is (chunk, n_games, n_rungs).
    Returns (chunk, n_stats) in STAT_NAMES order.
    """
    parts = [reach_draw.mean(axis=1)]
    parts.append(np.percentile(score_draw, SCORE_PERCENTILES, axis=1).T)
    parts.append(score_draw.mean(axis=1)[:, None])
    parts.append(np.median(score_draw, axis=1)[:, None])
    return np.concatenate(parts, axis=1)


def point_statistics(scores, max_tiles):
    """The statistic values of one arm's games, in STAT_NAMES order."""
    scores = np.asarray(scores, dtype=np.float64)
    max_tiles = np.asarray(max_tiles, dtype=np.int64)
    reach = _reach_matrix(max_tiles)
    return _stats_from_draw(scores[None, :], reach[None, :, :])[0]


def max_tile_histogram(max_tiles):
    """Counts of the largest tile on the final board, keyed by tile face value."""
    tiles, counts = np.unique(np.asarray(max_tiles, dtype=np.int64), return_counts=True)
    return {int(t): int(c) for t, c in zip(tiles, counts)}


def statistics(scores, max_tiles):
    """One arm's tail summary as a plain dict, with no interval.

    Intervals on a single arm are deliberately absent: a stage-2 comparison is reported as
    an interval on the difference, which `contrast` computes.
    """
    scores = np.asarray(scores, dtype=np.float64)
    max_tiles = np.asarray(max_tiles, dtype=np.int64)
    values = point_statistics(scores, max_tiles)
    out = {name: float(v) for name, v in zip(STAT_NAMES, values)}
    out["n_games"] = int(scores.size)
    out["max_tile_histogram"] = max_tile_histogram(max_tiles)
    for tile in REACH_TILES:
        out[f"n_reach_{tile}"] = int((max_tiles >= tile).sum())
    return out


def contrast(a_scores, a_max_tiles, b_scores, b_max_tiles,
             resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED, alpha=0.05):
    """Percentile bootstrap intervals on a minus b for every statistic.

    a is the treatment arm and b the matched-budget control. Returns a dict keyed by
    statistic name, each holding the two point values, the difference, its 95 percent
    percentile interval and whether that interval excludes zero.
    """
    a_scores = np.asarray(a_scores, dtype=np.float64)
    b_scores = np.asarray(b_scores, dtype=np.float64)
    a_reach = _reach_matrix(np.asarray(a_max_tiles, dtype=np.int64))
    b_reach = _reach_matrix(np.asarray(b_max_tiles, dtype=np.int64))

    rng = np.random.Generator(np.random.PCG64(seed))
    na, nb = a_scores.size, b_scores.size
    diffs = np.empty((resamples, len(STAT_NAMES)))
    done = 0
    while done < resamples:
        chunk = min(_CHUNK, resamples - done)
        idx_a = rng.integers(0, na, size=(chunk, na))
        idx_b = rng.integers(0, nb, size=(chunk, nb))
        stats_a = _stats_from_draw(a_scores[idx_a], a_reach[idx_a])
        stats_b = _stats_from_draw(b_scores[idx_b], b_reach[idx_b])
        diffs[done:done + chunk] = stats_a - stats_b
        done += chunk

    point_a = point_statistics(a_scores, np.asarray(a_max_tiles, dtype=np.int64))
    point_b = point_statistics(b_scores, np.asarray(b_max_tiles, dtype=np.int64))
    lo = np.quantile(diffs, alpha / 2, axis=0)
    hi = np.quantile(diffs, 1 - alpha / 2, axis=0)

    out = {}
    for i, name in enumerate(STAT_NAMES):
        out[name] = {
            "arm": float(point_a[i]),
            "control": float(point_b[i]),
            "difference": float(point_a[i] - point_b[i]),
            "difference_ci95": [float(lo[i]), float(hi[i])],
            "excludes_zero": bool(lo[i] > 0 or hi[i] < 0),
        }
    out["n_games"] = {"arm": int(na), "control": int(nb)}
    out["bootstrap"] = {"resamples": int(resamples), "seed": int(seed),
                        "kind": "two-sample percentile bootstrap on the difference"}
    return out
