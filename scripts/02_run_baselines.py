"""Run the baselines through the frozen eval harness and write results/baselines.json.

Baselines: uniform random over legal moves, one-step greedy merge, expectimax
depth 2, and expectimax depth 3, all on eval seeds 0..999. Depth 3 is timed on a
small sample first; if the projected full run exceeds the time budget the script
runs depth 3 on a reduced seed set (0..199) and records that in the output.
"""

import json
import os
import time

import numpy as np

from rl2048 import baselines
from rl2048 import evaluate

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

FULL_SEEDS = range(1000)
D3_TIME_BUDGET_SECONDS = 3 * 3600
D3_REDUCED_SEEDS = range(200)


def summarize(name, metrics):
    return (
        f"{name:<16} "
        f"mean={metrics['mean_score']:>9.1f} "
        f"[{metrics['mean_score_ci95'][0]:.0f}, {metrics['mean_score_ci95'][1]:.0f}]  "
        f"median={metrics['median_score']:>8.1f}  "
        f"P(>=1024)={metrics['p_reach_1024']:.3f}  "
        f"P(>=2048)={metrics['p_reach_2048']:.3f}  "
        f"moves={metrics['moves_mean']:>6.1f}"
    )


def run(name, policy, seeds):
    start = time.perf_counter()
    metrics = evaluate.evaluate(policy, seeds=seeds)
    metrics["wall_seconds"] = time.perf_counter() - start
    metrics["n_seeds"] = len(list(seeds))
    return metrics


def project_d3_time():
    """Time expectimax depth 3 on a small sample and project the full 1000-game run."""
    sample_seeds = range(10)
    start = time.perf_counter()
    evaluate.evaluate(baselines.expectimax_d3, seeds=sample_seeds)
    per_game = (time.perf_counter() - start) / 10
    return per_game, per_game * 1000


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    results = {}
    lines = []

    for name, policy in [
        ("random", baselines.random_legal),
        ("greedy_merge", baselines.greedy_merge),
        ("expectimax_d2", baselines.expectimax_d2),
    ]:
        print(f"running {name} ...", flush=True)
        metrics = run(name, policy, FULL_SEEDS)
        results[name] = metrics
        lines.append(summarize(name, metrics))
        print("  " + lines[-1], flush=True)

    print("projecting expectimax_d3 runtime ...", flush=True)
    per_game, projected = project_d3_time()
    print(f"  depth-3: ~{per_game:.2f} s/game, projected ~{projected / 3600:.2f} h for 1000 games", flush=True)

    if projected <= D3_TIME_BUDGET_SECONDS:
        print("running expectimax_d3 on full 1000 seeds ...", flush=True)
        d3_seeds = FULL_SEEDS
    else:
        print(f"projected over budget; running expectimax_d3 on reduced seeds {D3_REDUCED_SEEDS} ...", flush=True)
        d3_seeds = D3_REDUCED_SEEDS

    metrics = run("expectimax_d3", baselines.expectimax_d3, d3_seeds)
    metrics["reduced_seed_set"] = list(d3_seeds) != list(FULL_SEEDS)
    results["expectimax_d3"] = metrics
    lines.append(summarize("expectimax_d3", metrics))
    print("  " + lines[-1], flush=True)

    out_path = os.path.join(RESULTS_DIR, "baselines.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print()
    print("Baseline summary (eval seeds 0..999 unless noted):")
    for line in lines:
        print("  " + line)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
