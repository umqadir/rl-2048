"""Supplementary sampled-action evaluation of the PPO runs. Not pre-registered.

Example:
  python scripts/10_eval_ppo_sampled.py --runs-dir ~/ml-data/rl-2048/runs

Context, disclosed in docs/PROTOCOL.md section 8 (2026-07-20 entry): PPO's
deterministic argmax score sits below its training-time sampled score, because PPO
optimizes the expected return of its sampled policy and the argmax projection of a
still-stochastic policy is not that object. This script quantifies the gap on the final
checkpoints so the report can document it: same frozen harness, same seeds 0..999 as the
pre-registered evaluation, action selection by sampling from the masked softmax instead
of argmax. The whole run is deterministic given the harness's fixed policy seed.

The pre-registered numbers come from scripts/05_eval_agents.py and are unaffected by
anything here. The headline comparison uses those; this output is reported alongside,
labeled supplementary.
"""

import argparse
import json
import os
import time

from rl2048 import agents
from rl2048 import evaluate
from rl2048 import paths
from rl2048.model import get_device

# Reuse the run discovery and checkpoint selection of the pre-registered eval script so
# both evaluations always talk about the identical checkpoint files.
import importlib.util

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("eval_agents", os.path.join(_here, "05_eval_agents.py"))
_eval_agents = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_eval_agents)

DEFAULT_RUNS_DIR = os.path.expanduser("~/ml-data/rl-2048/runs")
RESULTS_DIR = os.path.join(os.path.dirname(_here), "results")


def main():
    parser = argparse.ArgumentParser(description="Supplementary sampled-action eval of PPO runs.")
    parser.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR)
    parser.add_argument("--out", default=os.path.join(RESULTS_DIR, "ppo_sampled_eval.json"))
    parser.add_argument("--n-games", type=int, default=1000,
                        help="eval games, from seed 0 up; matches the pre-registered 1000")
    parser.add_argument("--device", default=None, help="torch device, defaults to MPS when available")
    args = parser.parse_args()

    device = args.device or get_device()
    runs = [(a, s, c) for a, s, c in _eval_agents.find_runs(args.runs_dir) if a == "ppo"]
    if not runs:
        raise SystemExit(f"no ppo_seed* runs with checkpoints under {args.runs_dir}")

    seeds = range(args.n_games)
    results = {}
    for algo, seed, checkpoints in runs:
        path = _eval_agents.final_checkpoint(checkpoints)
        steps = _eval_agents.env_steps_of(path)
        print(f"sampled-eval ppo seed {seed} at {steps:,} env steps ...", flush=True)

        policy = agents.load_ppo_sampled_policy(path, device=device)
        start = time.perf_counter()
        metrics = evaluate.evaluate(policy, seeds=seeds)
        wall = time.perf_counter() - start

        results[f"ppo_seed{seed}"] = {
            "algo": algo,
            "seed": seed,
            "selection": "sampled",
            "checkpoint": paths.record(path, base=args.runs_dir),
            "env_steps": steps,
            "device": str(device),
            "policy_rng_seed": evaluate.POLICY_RNG_SEED,
            "wall_seconds": wall,
            "metrics": metrics,
        }
        print(f"  mean={metrics['mean_score']:.1f} "
              f"[{metrics['mean_score_ci95'][0]:.0f}, {metrics['mean_score_ci95'][1]:.0f}]  "
              f"P(>=2048)={metrics['p_reach_2048']:.3f}  ({wall / 60:.1f} min)", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {args.out} ({len(results)} runs)")


if __name__ == "__main__":
    main()
