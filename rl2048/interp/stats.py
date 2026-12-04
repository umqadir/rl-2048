"""Bootstrap confidence intervals and rank correlation for the interpretability metrics.

Every causal claim in the interp phase is an effect size with a confidence interval, so
the resampling lives in one place rather than being re-derived per analysis. The
convention matches the frozen eval harness (rl2048.evaluate): a percentile bootstrap with
the same fixed resample seed and resample count, so a CI computed here means the same
thing as a CI in the headline results table.

Three shapes of estimate are needed. A plain mean covers probe effect sizes and play
strength. A paired difference covers "ablated minus unablated over the same seeds", where
the pairing is what removes most of the variance. A ratio of means covers the patching
recovery fractions, where the per-pair ratio would explode whenever a pair's denominator
is near zero, so the ratio of the resampled means is taken instead and the resampling
keeps numerator and denominator on the same resampled pairs.
"""

import numpy as np

from ..evaluate import BOOTSTRAP_SEED, BOOTSTRAP_RESAMPLES

# Resampling in blocks keeps the index matrix small for large suites while leaving the
# draw sequence a deterministic function of the seed.
_BLOCK = 1000


def _resampled_means(values, resamples, seed):
    """Bootstrap distribution of the mean of one or more paired quantities.

    values is (n,) or (k, n) holding k quantities measured on the same n items. The same
    resampled item indices are used across the k rows, which is what keeps a ratio or a
    difference of means coherent within a resample. Returns (k, resamples).
    """
    values = np.atleast_2d(np.asarray(values, dtype=np.float64))
    n = values.shape[1]
    if n == 0:
        raise ValueError("cannot bootstrap an empty sample")
    rng = np.random.Generator(np.random.PCG64(seed))
    out = np.empty((values.shape[0], resamples))
    done = 0
    while done < resamples:
        size = min(_BLOCK, resamples - done)
        idx = rng.integers(0, n, size=(size, n))
        out[:, done:done + size] = values[:, idx].mean(axis=2)
        done += size
    return out


def _percentiles(draws, alpha):
    lo = float(np.quantile(draws, alpha / 2))
    hi = float(np.quantile(draws, 1 - alpha / 2))
    return lo, hi


def bootstrap_ci_mean(values, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED, alpha=0.05):
    """Percentile bootstrap CI for the mean. Returns (mean, lo, hi)."""
    values = np.asarray(values, dtype=np.float64)
    draws = _resampled_means(values, resamples, seed)[0]
    lo, hi = _percentiles(draws, alpha)
    return float(values.mean()), lo, hi


def bootstrap_ci_paired_diff(a, b, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED, alpha=0.05):
    """Percentile bootstrap CI for mean(a - b) over paired items. Returns (mean, lo, hi).

    Pairing matters: a and b must be measured on the same items in the same order, for
    instance an ablated and an unablated policy played on the same game seeds.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("paired difference needs matching shapes")
    return bootstrap_ci_mean(a - b, resamples=resamples, seed=seed, alpha=alpha)


def bootstrap_ci_ratio_of_means(numerator, denominator, resamples=BOOTSTRAP_RESAMPLES,
                                seed=BOOTSTRAP_SEED, alpha=0.05):
    """Percentile bootstrap CI for mean(numerator) / mean(denominator). Returns (ratio, lo, hi).

    The two arrays are per-item quantities on the same items, resampled together. Used for
    patching recovery fractions, where the numerator is how far the patched run moved and
    the denominator is the full clean-to-corrupted gap. Returns nan bounds if the
    denominator mean is zero.
    """
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    if numerator.shape != denominator.shape:
        raise ValueError("ratio of means needs matching shapes")
    draws = _resampled_means(np.stack([numerator, denominator]), resamples, seed)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = draws[0] / draws[1]
        point = float(numerator.mean() / denominator.mean())
    ratios = ratios[np.isfinite(ratios)]
    if ratios.size == 0:
        return point, float("nan"), float("nan")
    lo, hi = _percentiles(ratios, alpha)
    return point, lo, hi


def ci_excludes_zero(lo, hi):
    """Whether a confidence interval excludes zero, the bar a causal claim has to clear."""
    if not np.isfinite(lo) or not np.isfinite(hi):
        return False
    return (lo > 0.0) or (hi < 0.0)


def rankdata(values):
    """Ranks of a 1-D array with ties averaged, the ranking Spearman expects.

    Written out rather than pulled from scipy because this project stays on numpy, torch,
    matplotlib and the standard library.
    """
    values = np.asarray(values, dtype=np.float64)
    n = values.size
    order = values.argsort(kind="stable")
    ranks = np.empty(n, dtype=np.float64)
    sorted_values = values[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def spearman(x, y):
    """Spearman rank correlation. Returns nan when either input is constant.

    A constant input has no ranks to correlate, which happens for a degenerate value
    function, and nan is the honest answer rather than zero.
    """
    rx = rankdata(x)
    ry = rankdata(y)
    if rx.std() == 0.0 or ry.std() == 0.0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])
