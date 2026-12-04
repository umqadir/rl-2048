"""Train a PPO agent on 2048 and write checkpoints and a JSONL training log.

Example:
  python scripts/03_train_ppo.py --steps 10000000 --seed 0

Checkpoints go to {ckpt-dir}/ppo_seed{seed}/ on the log-spaced schedule; the training
log is one JSONL line per update. Key hyperparameters can be overridden on the command
line for pilot runs; the defaults are the frozen main-run config in rl2048.ppo.PPOConfig.
--separate-value-trunk and --value-norm switch on the two PPOConfig options that default
off (docs/PPO_PILOTS.md).
"""

import os
import argparse

from rl2048 import ppo
from rl2048.model import build_ppo_net, count_params

DEFAULT_CKPT_DIR = os.path.expanduser("~/ml-data/rl-2048/runs")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def main():
    parser = argparse.ArgumentParser(description="Train PPO on 2048.")
    parser.add_argument("--steps", type=int, required=True, help="total env steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR)
    parser.add_argument("--log", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--rollout-len", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--gae-lambda", type=float, default=None)
    parser.add_argument("--clip", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--minibatches", type=int, default=None)
    parser.add_argument("--entropy-coef", type=float, default=None)
    parser.add_argument("--value-coef", type=float, default=None)
    parser.add_argument("--max-grad-norm", type=float, default=None)
    parser.add_argument("--reward-scale", type=float, default=None)
    parser.add_argument("--separate-value-trunk", action="store_true")
    parser.add_argument("--value-norm", action="store_true")
    args = parser.parse_args()

    config = ppo.PPOConfig()
    overrides = {
        "n_envs": args.n_envs,
        "rollout_len": args.rollout_len,
        "lr": args.lr,
        "gamma": args.gamma,
        "gae_lambda": args.gae_lambda,
        "clip": args.clip,
        "epochs": args.epochs,
        "minibatches": args.minibatches,
        "entropy_coef": args.entropy_coef,
        "value_coef": args.value_coef,
        "max_grad_norm": args.max_grad_norm,
        "reward_scale": args.reward_scale,
    }
    for key, value in overrides.items():
        if value is not None:
            setattr(config, key, value)
    if args.separate_value_trunk:
        config.shared_trunk = False
    if args.value_norm:
        config.value_norm = True

    log_path = args.log
    if log_path is None:
        log_path = os.path.join(RESULTS_DIR, "train_logs", f"ppo_seed{args.seed}.jsonl")

    param_count = count_params(build_ppo_net(config.trunk, config.shared_trunk, config.value_norm))
    print(f"PPO trunk+head parameters: {param_count:,}", flush=True)
    print(f"config: {config}", flush=True)
    print(f"logging to {log_path}", flush=True)

    ppo.train(config, args.steps, args.ckpt_dir, log_path, args.seed, resume=args.resume)


if __name__ == "__main__":
    main()
