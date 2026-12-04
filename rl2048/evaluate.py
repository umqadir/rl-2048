"""Frozen evaluation harness.

A policy is played over a fixed set of per-game seeds. Each game draws its spawns
from its own Generator(PCG64(seed)), so the environment side of every game is
exactly reproducible from its seed. Games run in a single batched loop for speed:
moves are applied to the whole batch at once, and each game's spawn is drawn from
its own generator.

Score is the cumulative merge reward (the standard 2048 game score). The reported
max tile is the largest tile on the final board, which is also the largest tile
seen during the game because tiles never shrink.

Stochastic policies (the random baseline) draw from one fixed-seed generator, so a
whole evaluate() call is deterministic; individual games of a stochastic policy are
not independently reproducible from their spawn seed alone.

The harness assumes what every policy in this repository does: that illegal moves are
masked, so a policy returns a legal action whenever one exists. It reads a no-op action as
"this board is over" and does not check the claim, which is the one way a caller can be
scored wrongly here rather than told it is wrong; see the terminal test in the loop below.
This is documented rather than enforced because the harness is frozen: the committed
evaluations were produced by exactly this code, and nothing that could change a number is
being added to it after the fact.
"""

import json

import numpy as np

from . import env

# Fixed generator seed for stochastic policies, so evaluate() is deterministic.
POLICY_RNG_SEED = 20480

# Fixed resample seed for the bootstrap confidence intervals.
BOOTSTRAP_SEED = 424242
BOOTSTRAP_RESAMPLES = 10000

# Safety cap on moves per game; real 2048 games end far below this.
MAX_MOVES = 100000


def _bootstrap_ci_mean(values, resamples, seed, alpha=0.05):
    """Percentile bootstrap CI for the mean."""
    rng = np.random.Generator(np.random.PCG64(seed))
    n = len(values)
    means = np.empty(resamples)
    for i in range(resamples):
        idx = rng.integers(0, n, size=n)
        means[i] = values[idx].mean()
    lo = np.quantile(means, alpha / 2)
    hi = np.quantile(means, 1 - alpha / 2)
    return float(lo), float(hi)


def _wilson_ci(successes, total, z=1.959963984540054):
    """Wilson score interval for a binomial proportion (95% by default)."""
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = (z / denom) * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return float(center - half), float(center + half)


def evaluate(policy, n_games=1000, seeds=None, out_path=None):
    """Play a policy over the seed set and return a metrics dict.

    policy is a callable f(boards, rng) -> actions (see baselines). If out_path is
    given, the metrics dict is also written there as JSON.
    """
    if seeds is None:
        seeds = range(n_games)
    seeds = list(seeds)
    n = len(seeds)

    rngs = [np.random.Generator(np.random.PCG64(s)) for s in seeds]
    policy_rng = np.random.Generator(np.random.PCG64(POLICY_RNG_SEED))

    boards = np.zeros((n, 4, 4), dtype=np.int8)
    for i in range(n):
        boards[i] = env.spawn_single(env.spawn_single(boards[i], rngs[i]), rngs[i])

    scores = np.zeros(n, dtype=np.int64)
    moves = np.zeros(n, dtype=np.int64)
    alive = np.ones(n, dtype=bool)

    step = 0
    while alive.any() and step < MAX_MOVES:
        live = np.where(alive)[0]
        actions = policy(boards[live], policy_rng)
        new, rewards, changed = env.apply_actions(boards[live], actions)

        moved = live[changed]
        boards[moved] = new[changed]
        scores[moved] += rewards[changed]
        moves[moved] += 1
        for i in moved:
            boards[i] = env.spawn_single(boards[i], rngs[i])

        # A live board whose chosen action did not change anything has no legal move.
        # True only for a policy that masks: one that returned an illegal action while a
        # legal move existed would have its game ended and scored here, quietly and low.
        alive[live[~changed]] = False
        # Boards that just moved may now be terminal after spawning.
        if moved.size:
            terminal = ~env.legal_moves(boards[moved]).any(axis=1)
            alive[moved[terminal]] = False
        step += 1

    max_exps = boards.reshape(n, 16).max(axis=1)
    max_tiles = np.where(max_exps > 0, 1 << max_exps.astype(np.int64), 0)

    scores_f = scores.astype(np.float64)
    ci_lo, ci_hi = _bootstrap_ci_mean(scores_f, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED)
    q1, q3 = np.quantile(scores_f, [0.25, 0.75])

    tile_hist = {int(t): int(c) for t, c in zip(*np.unique(max_tiles, return_counts=True))}

    reach_1024 = int((max_exps >= 10).sum())
    reach_2048 = int((max_exps >= 11).sum())
    w1024_lo, w1024_hi = _wilson_ci(reach_1024, n)
    w2048_lo, w2048_hi = _wilson_ci(reach_2048, n)

    metrics = {
        "n_games": n,
        "mean_score": float(scores_f.mean()),
        "mean_score_ci95": [ci_lo, ci_hi],
        "median_score": float(np.median(scores_f)),
        "iqr_score": [float(q1), float(q3)],
        "max_tile_histogram": tile_hist,
        "p_reach_1024": reach_1024 / n,
        "p_reach_1024_ci95": [w1024_lo, w1024_hi],
        "p_reach_2048": reach_2048 / n,
        "p_reach_2048_ci95": [w2048_lo, w2048_hi],
        "moves_mean": float(moves.mean()),
        "moves_median": float(np.median(moves)),
        "moves_max": int(moves.max()),
        "scores": scores.tolist(),
        "max_tiles": max_tiles.tolist(),
    }

    if out_path is not None:
        with open(out_path, "w") as f:
            json.dump(metrics, f, indent=2)

    return metrics
