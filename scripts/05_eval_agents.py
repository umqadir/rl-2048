"""Evaluate every trained run's final checkpoint through the frozen eval harness.

Example:
  python scripts/05_eval_agents.py --runs-dir ~/ml-data/rl-2048/runs

Walks the runs directory for {algo}_seed{seed} directories, takes each run's final
checkpoint (the highest env-step file, not latest.pt, so the exact step is recorded),
builds the deterministic eval policy through rl2048.agents, and plays the pre-registered
seeds 0..999. Results go to results/agents_eval.json, one entry per run, holding the whole
metrics dict including the per-game scores and max tiles that the report pools from.

The eval protocol is frozen: seeds 0..999, deterministic action selection, illegal moves
masked. Nothing here chooses a checkpoint by score.
"""

import argparse
import glob
import json
import os
import re
import time

from rl2048 import agents
from rl2048 import evaluate
from rl2048 import paths
from rl2048.model import get_device

DEFAULT_RUNS_DIR = os.path.expanduser("~/ml-data/rl-2048/runs")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

EVAL_SEEDS = range(1000)

_RUN_NAME = re.compile(r"^(?P<algo>ppo|td)_seed(?P<seed>\d+)$")

POLICY_LOADERS = {"ppo": agents.load_ppo_policy, "td": agents.load_td_policy}


def find_runs(runs_dir):
    """Every {algo}_seed{seed} directory holding at least one checkpoint, sorted."""
    runs = []
    for path in sorted(glob.glob(os.path.join(runs_dir, "*"))):
        match = _RUN_NAME.match(os.path.basename(path))
        if not match or not os.path.isdir(path):
            continue
        checkpoints = sorted(glob.glob(os.path.join(path, "ckpt_*.pt")))
        if checkpoints:
            runs.append((match.group("algo"), int(match.group("seed")), checkpoints))
    return runs


def final_checkpoint(checkpoints):
    """The last checkpoint of a run. Names are zero-padded by env step, so sorting is enough."""
    return sorted(checkpoints)[-1]


def env_steps_of(path):
    """The env-step count a checkpoint filename encodes."""
    return int(re.search(r"ckpt_(\d+)\.pt$", os.path.basename(path)).group(1))


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained agents on the frozen eval seeds.")
    parser.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR)
    parser.add_argument("--out", default=os.path.join(RESULTS_DIR, "agents_eval.json"))
    parser.add_argument("--n-games", type=int, default=len(EVAL_SEEDS),
                        help="eval games, from seed 0 up; the pre-registered value is 1000")
    parser.add_argument("--device", default=None, help="torch device, defaults to MPS when available")
    args = parser.parse_args()

    device = args.device or get_device()
    runs = find_runs(args.runs_dir)
    if not runs:
        raise SystemExit(f"no {'{algo}'}_seed{'{seed}'} runs with checkpoints under {args.runs_dir}")

    seeds = range(args.n_games)
    results = {}
    for algo, seed, checkpoints in runs:
        path = final_checkpoint(checkpoints)
        steps = env_steps_of(path)
        print(f"evaluating {algo} seed {seed} at {steps:,} env steps ...", flush=True)

        policy = POLICY_LOADERS[algo](path, device=device)
        start = time.perf_counter()
        metrics = evaluate.evaluate(policy, seeds=seeds)
        wall = time.perf_counter() - start

        results[f"{algo}_seed{seed}"] = {
            "algo": algo,
            "seed": seed,
            "checkpoint": paths.record(path, base=args.runs_dir),
            "env_steps": steps,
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
