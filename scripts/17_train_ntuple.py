"""Train an n-tuple afterstate value network by TD(0) and write weights and a JSONL log.

Example:
  python scripts/17_train_ntuple.py --steps 50000000 --seed 0 --patterns 8x6

Stage 2, post-registration. The registered stage-1 comparison is untouched by this script:
it writes only under results/stage2/ and its own weight directory, and it reads nothing the
registered analysis depends on.

The n-tuple network is the standard architecture for 2048 and stage 1 had no such baseline,
so nothing in the registered comparison establishes whether the transformer trunk was a
reasonable architecture for the job or an expensive detour. This trains one to the same
50,000,000 environment-step budget the registered runs used, with the same learning rule
(afterstate TD(0)) and the same environment, so the only thing that differs is the function
approximator.

Weights are 512 MiB for the 8x6 pattern set and 256 MiB for 4x6, so they are written outside
the repository (default ~/ml-data/rl-2048/stage2/ntuple), as the stage-1 checkpoints are.
The training log is small and is committed under results/stage2/train_logs/.
"""

import argparse
import json
import os
import time

from rl2048 import ntuple

DEFAULT_WEIGHT_DIR = os.path.expanduser("~/ml-data/rl-2048/stage2/ntuple")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
STAGE2_DIR = os.path.join(RESULTS_DIR, "stage2")

# The registered stage-1 budget, in environment steps. The n-tuple run matches it exactly.
STAGE1_BUDGET = 50_000_000


def run_name(pattern_set, seed):
    return f"ntuple_{pattern_set}_seed{seed}"


def main():
    parser = argparse.ArgumentParser(description="Train an n-tuple afterstate value network.")
    parser.add_argument("--steps", type=int, default=STAGE1_BUDGET,
                        help="total env steps; the stage-1 budget is 50000000")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--patterns", default=ntuple.DEFAULT_PATTERN_SET,
                        choices=sorted(ntuple.PATTERN_SETS))
    parser.add_argument("--alpha", type=float, default=0.1,
                        help="step size on the value; each of the n_features table entries "
                             "receives alpha / n_features of the TD error")
    parser.add_argument("--chunk-steps", type=int, default=1_000_000,
                        help="env steps between log lines; invisible to the algorithm")
    parser.add_argument("--weight-dir", default=DEFAULT_WEIGHT_DIR)
    parser.add_argument("--log", default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    name = run_name(args.patterns, args.seed)
    log_path = args.log or os.path.join(STAGE2_DIR, "train_logs", f"{name}.jsonl")
    weight_path = os.path.join(args.weight_dir, f"{name}.npz")

    network = ntuple.NTupleNetwork(args.patterns)
    print(f"{name}: {len(network.patterns)} patterns x 8 orientations = "
          f"{network.n_features} table lookups per value, "
          f"{network.n_weights:,} weights ({network.n_weights * 4 / 2**20:.0f} MiB)", flush=True)
    print(f"budget {args.steps:,} env steps, alpha {args.alpha}, greedy (no exploration)",
          flush=True)
    print(f"logging to {log_path}", flush=True)

    started = time.time()
    record = ntuple.train(network, args.steps, log_path=log_path, seed=args.seed,
                          alpha=args.alpha, chunk_steps=args.chunk_steps,
                          progress=not args.quiet)
    network.save(weight_path)

    record.update({
        "run": name,
        "pattern_set": args.patterns,
        "seed": args.seed,
        "alpha": args.alpha,
        "n_features": network.n_features,
        "n_weights": network.n_weights,
        "occupancy": network.occupancy(),
        "weights": os.path.basename(weight_path),
        "started_unix": started,
    })
    summary_path = os.path.join(os.path.dirname(os.path.abspath(log_path)),
                                f"{name}_summary.json")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(record, f, indent=2)

    print(f"\n{name}: {record['env_steps']:,} env steps, {record['games']:,} games, "
          f"{record['wall_seconds'] / 60:.1f} min, "
          f"training score {record['mean_score_recent_completed_games']:.0f}", flush=True)
    print(f"wrote {weight_path} and {summary_path}", flush=True)


if __name__ == "__main__":
    main()
