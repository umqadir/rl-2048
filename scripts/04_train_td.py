"""Train an afterstate TD(0) agent on 2048 and write checkpoints and a JSONL log.

Example:
  python scripts/04_train_td.py --steps 10000000 --seed 0

Checkpoints go to {ckpt-dir}/td_seed{seed}/ on the log-spaced schedule; the training
log is a JSONL line every log-every optimizer steps. Key hyperparameters can be
overridden on the command line for pilot runs; the defaults are the pilot config in
rl2048.td.TDConfig.
"""

import os
import argparse

from rl2048 import td
from rl2048.model import ValueNet, count_params

DEFAULT_CKPT_DIR = os.path.expanduser("~/ml-data/rl-2048/runs")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def main():
    parser = argparse.ArgumentParser(description="Train afterstate TD(0) on 2048.")
    parser.add_argument("--steps", type=int, required=True, help="total env steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR)
    parser.add_argument("--log", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--reward-scale", type=float, default=None)
    parser.add_argument("--eps-start", type=float, default=None)
    parser.add_argument("--eps-end", type=float, default=None)
    parser.add_argument("--eps-fraction", type=float, default=None)
    parser.add_argument("--update-every", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    args = parser.parse_args()

    config = td.TDConfig()
    overrides = {
        "n_envs": args.n_envs,
        "lr": args.lr,
        "gamma": args.gamma,
        "reward_scale": args.reward_scale,
        "eps_start": args.eps_start,
        "eps_end": args.eps_end,
        "eps_fraction": args.eps_fraction,
        "update_every": args.update_every,
        "log_every": args.log_every,
    }
    for key, value in overrides.items():
        if value is not None:
            setattr(config, key, value)

    log_path = args.log
    if log_path is None:
        log_path = os.path.join(RESULTS_DIR, "train_logs", f"td_seed{args.seed}.jsonl")

    param_count = count_params(ValueNet(config.trunk))
    print(f"TD trunk+head parameters: {param_count:,}", flush=True)
    print(f"config: {config}", flush=True)
    print(f"logging to {log_path}", flush=True)

    td.train(config, args.steps, args.ckpt_dir, log_path, args.seed, resume=args.resume)


if __name__ == "__main__":
    main()
