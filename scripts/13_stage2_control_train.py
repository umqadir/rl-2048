"""Stage-2 control arm: the registered afterstate TD(0) recipe at the reduced stage-2 budget.

Example:
  python scripts/13_stage2_control_train.py --seed 10

Stage 2, post-registration. The registered stage-1 comparison is untouched: this writes only
under results/stage2/ and its own checkpoint directory, and reads nothing the registered
analysis depends on.

This arm is the matched-budget reference the stage-2 treatment arms are differenced against.
It calls rl2048.td.train with an unmodified rl2048.td.TDConfig, so the recipe is the stage-1
recipe character for character; the only change is the budget, 8,000,000 environment steps
instead of the registered 50,000,000. The reduction is forced by compute: a stage-1 run took
30.6 hours on this machine (453 environment steps per second, three runs logged), so two
stage-2 arms at two seeds each at the registered budget would take about 122 hours. The same
8,000,000-step budget is applied identically to every arm, which is the property the
comparison needs; absolute numbers at this budget are not estimates of 50,000,000-step
performance, since the stage-1 logs were still improving over that range (training mean
score about 11,000 at 8,000,000 steps against 18,712, 24,544 and 27,852 at 50,000,000).

Reducing the budget is not the same as stopping a stage-1 run early, and the difference is
one registered hyperparameter: eps_fraction=0.5 anneals epsilon over the first half of
whatever budget is given, so this arm is fully greedy from 4,000,000 steps on while a
stage-1 run at that step count is still at epsilon 0.084. scripts/16_stage2_control_curve.py
reports both training scores with the epsilon in force beside each. What the matched budget
buys is that every stage-2 arm sits on the identical schedule, so an arm-minus-control
difference is not confounded by it.

The budget divides the vector width exactly: 8,000,000 / 512 environments = 15,625 vector
steps, so the step counter stops on 8,000,000 rather than overshooting it, and epsilon
anneals from 0.10 to 0.0 over the first 4,000,000 steps under the config's eps_fraction=0.5.

Training seeds are 10 and 11, disjoint from the stage-1 training seeds 0 to 2. Evaluation is
a separate script (scripts/15_stage2_tail_eval.py) and runs on fresh spawn seeds 3000 to
3999, never the registered evaluation seeds 0 to 999.

Checkpoints are 9.6 MiB each on a schedule of about sixteen per run, so they go outside the
repository (default ~/ml-data/rl-2048/stage2/control), as the stage-1 checkpoints did. The
training log is small and is committed under results/stage2/train_logs/.
"""

import argparse
import os

from rl2048 import td
from rl2048.model import ValueNet, count_params

DEFAULT_CKPT_DIR = os.path.expanduser("~/ml-data/rl-2048/stage2/control")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
STAGE2_DIR = os.path.join(RESULTS_DIR, "stage2")

# The stage-2 budget, in environment steps, applied identically to every stage-2 arm.
STAGE2_BUDGET = 8_000_000

# The registered stage-1 budget, for the record of what fraction of it this is.
STAGE1_BUDGET = 50_000_000

# Training seeds for the stage-2 arms, disjoint from the stage-1 training seeds 0 to 2.
STAGE2_TRAIN_SEEDS = (10, 11)


def log_path_for(seed, stage2_dir=STAGE2_DIR):
    """The committed training log for one control run."""
    return os.path.join(stage2_dir, "train_logs", f"td_control_seed{seed}.jsonl")


def control_config():
    """The stage-1 recipe, unmodified.

    Returned rather than constructed inline so a test can assert that the control arm runs
    the registered defaults and not a variant of them.
    """
    return td.TDConfig()


def main():
    parser = argparse.ArgumentParser(
        description="Stage-2 control arm: registered TD(0) recipe at 8,000,000 env steps.")
    parser.add_argument("--seed", type=int, required=True,
                        help=f"training seed; the stage-2 arms use {STAGE2_TRAIN_SEEDS}")
    parser.add_argument("--steps", type=int, default=STAGE2_BUDGET,
                        help="env-step budget; the stage-2 budget is the default")
    parser.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR)
    parser.add_argument("--log", default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = control_config()
    if args.steps % config.n_envs != 0:
        raise SystemExit(f"budget {args.steps} is not a multiple of n_envs {config.n_envs}; "
                         "the step counter would overshoot the budget")

    log_path = args.log or log_path_for(args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)

    print(f"stage 2, post-registration: control arm, seed {args.seed}", flush=True)
    print(f"budget {args.steps:,} env steps "
          f"({args.steps / STAGE1_BUDGET:.0%} of the registered stage-1 budget), "
          f"{args.steps // config.n_envs:,} vector steps of {config.n_envs} envs", flush=True)
    print(f"TD trunk+head parameters: {count_params(ValueNet(config.trunk)):,}", flush=True)
    print(f"config: {config}", flush=True)
    print(f"logging to {log_path}", flush=True)

    td.train(config, args.steps, args.ckpt_dir, log_path, args.seed, resume=args.resume)


if __name__ == "__main__":
    main()
