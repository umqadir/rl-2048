"""Stage-2 symmetry-augmentation arm: train it, and evaluate it under orbit-averaged acting.

POST-REGISTRATION, ADDITIVE. The frozen stage-1 comparison stands exactly as reported on the
registered spawn seeds 0-999 and is not revised here. Every number this script produces comes
from FRESH spawn seeds 3000-3999 (rl2048.stage2.EVAL_SEEDS) and lands under results/stage2/
and results/figures/stage2/.

The arm. Control is the stage-1 afterstate TD(0) recipe (rl2048/td.py) at the reduced stage-2
budget. This arm is that recipe with one change: every TD update trains the value net on all
eight D4 images of each afterstate in the batch, every image regressed toward the same scalar
target, so the update batch goes from 512 boards to 4,096. Acting during training is
unchanged, and the primary evaluation uses the raw one-ply argmax policy from rl2048.agents,
so the eval harness is identical across arms. The env-step budget is matched at 8,000,000;
the extra gradient compute per env step is inherent to the intervention and is disclosed,
since the registered budget currency is environment interaction rather than compute.

Division of labour with the shared stage-2 evaluation. The primary, raw-policy evaluation of
every arm goes through scripts/15_stage2_tail_eval.py, which is arm-agnostic, so this arm's
headline numbers are produced by the same code as the control's:

  python scripts/15_stage2_tail_eval.py --arm symmetry \\
      --runs-dir ~/ml-data/rl-2048/stage2/runs --control results/stage2/control_eval.json

This script adds the one evaluation that shared path does not cover: the separately labeled
secondary rule that averages V over the eight-orientation orbit at act time. That rule is run
for BOTH this arm and the control, since orbit averaging at inference time is a free version
of the same intervention that needs no training. The statistics, the difference bootstrap,
the evaluation seeds and the game loop all come from the same shared modules the primary path
uses (rl2048.stage2.tail, rl2048.stage2, rl2048.evaluate), so nothing here can make this arm
differ from the control by its reporting code.

Usage:
  python scripts/14_stage2_symmetry.py train --seed 10
  python scripts/14_stage2_symmetry.py eval --arm control_orbit --policy orbit \\
      --runs-dir ~/ml-data/rl-2048/stage2/control
  python scripts/14_stage2_symmetry.py eval --arm symmetry_orbit --policy orbit \\
      --runs-dir ~/ml-data/rl-2048/stage2/runs \\
      --control results/stage2/control_orbit_eval.json
  python scripts/14_stage2_symmetry.py steps ~/ml-data/rl-2048/stage2/runs/tdsym_seed10 \\
      ~/ml-data/rl-2048/stage2/control/td_seed10

steps prints the env steps at which every listed run has a checkpoint. Both arms step 512
envs at a time and share the checkpoint schedule, so their checkpoints land on identical step
counts; --at-steps then evaluates both at the same step when neither has reached the budget,
which keeps a comparison matched-budget at a lower budget rather than mismatching it at a
higher one.
"""

import argparse
import glob
import json
import os
import re
import time

import matplotlib

matplotlib.use("Agg")  # figures are written to disk, never shown, so no GUI backend

import matplotlib.pyplot as plt
import numpy as np

from rl2048 import agents
from rl2048 import evaluate
from rl2048 import paths
from rl2048 import report
from rl2048 import stage2
from rl2048 import stage2_symmetry
from rl2048 import td
from rl2048.stage2 import tail
from rl2048.model import ValueNet, count_params, get_device

def _json_default(o):
    """Coerce numpy scalars and arrays so results serialise."""
    import numpy as np

    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGE2_DIR = os.path.join(REPO_ROOT, "results", "stage2")
FIGURES_DIR = os.path.join(REPO_ROOT, "results", "figures", "stage2")
DEFAULT_CKPT_DIR = os.path.expanduser("~/ml-data/rl-2048/stage2/runs")

TRAINING_SEEDS = (10, 11)
ALGO = "tdsym"

# The registered stage-1 evaluation seeds, named so the disjointness check below tests a set
# rather than a comment. No stage-2 number is ever produced on them.
REGISTERED_EVAL_SEEDS = range(1000)

SEED_NOTE = (f"evaluated on fresh spawn seeds {stage2.EVAL_SEEDS.start} to "
             f"{stage2.EVAL_SEEDS.stop - 1}, never the registered "
             f"{REGISTERED_EVAL_SEEDS.start} to {REGISTERED_EVAL_SEEDS.stop - 1}")

POLICY_LOADERS = {"raw": agents.load_td_policy, "orbit": stage2_symmetry.load_td_orbit_policy}
POLICY_NOTES = {
    "raw": ("primary acting rule: greedy one-ply argmax of r/reward_scale + V(afterstate), "
            "the frozen harness convention, identical across arms"),
    "orbit": ("secondary acting rule, separately labeled: greedy one-ply argmax of "
              "r/reward_scale + the mean of V over the eight D4 images of the afterstate; an "
              "inference-time-only version of the intervention, run for this arm and for the "
              "control"),
}


def budget_note(steps):
    """The budget disclaimer, stated against the env-step count actually evaluated.

    The count is carried explicitly so a comparison run at a lower step than the design's
    8,000,000 says so wherever it is reported instead of inheriting the design's number.
    """
    return (f"budget-limited: {steps:,} env steps per run, "
            f"{100 * steps / stage2.STAGE1_BUDGET_ENV_STEPS:.1f} percent of the registered "
            f"stage-1 budget of {stage2.STAGE1_BUDGET_ENV_STEPS:,}, applied identically to "
            "every arm; stage-1 runs were still improving at 50M, so absolute numbers here do "
            "not estimate 50M performance and only the matched-budget contrast is interpretable")


# ----------------------------------------------------------------------------- train

def cmd_train(args):
    config = td.TDConfig(symmetry_augment=True)
    if args.n_envs is not None:
        config.n_envs = args.n_envs
    if config.n_envs and args.steps % config.n_envs:
        print(f"note: {args.steps:,} is not a multiple of {config.n_envs} envs, so the run "
              f"stops at the first vector step past the budget", flush=True)

    log_path = args.log or os.path.join(STAGE2_DIR, "train_logs", f"{ALGO}_seed{args.seed}.jsonl")
    print(f"stage 2, post-registration: symmetry-augmentation arm", flush=True)
    print(stage2.POST_REGISTRATION_NOTE, flush=True)
    print(f"TD trunk+head parameters: {count_params(ValueNet(config.trunk)):,}", flush=True)
    print(f"config: {config}", flush=True)
    print(f"budget: {budget_note(args.steps)}", flush=True)
    print(f"checkpoints: {os.path.join(args.ckpt_dir, f'{ALGO}_seed{args.seed}')}", flush=True)
    print(f"logging to {log_path}", flush=True)

    td.train(config, args.steps, args.ckpt_dir, log_path, args.seed,
             resume=args.resume, algo=ALGO)


# ------------------------------------------------------------------- checkpoint choice

_RUN_NAME = re.compile(r"^(?P<name>[A-Za-z0-9]+)_seed(?P<seed>\d+)$")


def checkpoints_of(run_dir):
    """A run's step-named checkpoints, sorted by env step. latest.pt is never returned.

    latest.pt is excluded so the evaluated step count is exactly the one in the filename and
    two arms can be matched on it.
    """
    return sorted(glob.glob(os.path.join(run_dir, "ckpt_*.pt")))


def env_steps_of(path):
    """The env-step count a checkpoint filename encodes."""
    return int(re.search(r"ckpt_(\d+)\.pt$", os.path.basename(path)).group(1))


def find_runs(runs_dir):
    """Every {name}_seed{n} directory under runs_dir holding a step-named checkpoint.

    Same rule as the shared stage-2 evaluation script, so both read a runs directory the
    same way.
    """
    runs = []
    for path in sorted(glob.glob(os.path.join(runs_dir, "*"))):
        match = _RUN_NAME.match(os.path.basename(path))
        if not match or not os.path.isdir(path):
            continue
        if checkpoints_of(path):
            runs.append((int(match.group("seed")), path))
    return sorted(runs)


def select_checkpoint(run_dir, at_steps=None):
    """The run's checkpoint at at_steps, or its highest-step checkpoint when at_steps is None.

    An unavailable step raises with the steps the run does have, rather than silently falling
    back to a different budget.
    """
    files = checkpoints_of(run_dir)
    if not files:
        raise SystemExit(f"no ckpt_*.pt under {run_dir}")
    if at_steps is None:
        return files[-1]
    for path in files:
        if env_steps_of(path) == at_steps:
            return path
    raise SystemExit(f"{run_dir} has no checkpoint at {at_steps:,} env steps; it has "
                     f"{[env_steps_of(p) for p in files]}")


def common_steps(run_dirs):
    """Env steps at which every listed run has a checkpoint, ascending.

    The largest entry is the highest budget at which the arms can still be compared like for
    like when none of them has finished.
    """
    per_run = [{env_steps_of(p) for p in checkpoints_of(os.path.normpath(os.path.expanduser(d)))}
               for d in run_dirs]
    return sorted(set.intersection(*per_run)) if per_run else []


def cmd_steps(args):
    for run_dir in args.run_dirs:
        path = os.path.normpath(os.path.expanduser(run_dir))
        steps = [env_steps_of(p) for p in checkpoints_of(path)]
        print(f"{os.path.basename(path):<20} {len(steps):>3} checkpoints, last "
              f"{max(steps) if steps else 0:,}")
    shared = common_steps(args.run_dirs)
    print(f"\ncommon steps: {[f'{s:,}' for s in shared]}")
    if shared:
        print(f"highest matched budget available: {max(shared):,} env steps")


# ------------------------------------------------------------------------------ eval

def pooled_games(run_blocks):
    """One arm's per-game scores and max tiles, concatenated across its runs in seed order."""
    ordered = sorted(run_blocks, key=lambda b: b["seed"])
    scores = np.concatenate([np.asarray(b["metrics"]["scores"], dtype=np.float64)
                             for b in ordered])
    tiles = np.concatenate([np.asarray(b["metrics"]["max_tiles"], dtype=np.int64)
                            for b in ordered])
    return scores, tiles


def histogram_contrast(arm_tiles, control_tiles):
    """Difference interval on the fraction of games in each max-tile bin.

    tail.contrast covers the reach ladder and the score statistics; this covers the rest of
    what the design asks for, the full max-tile distribution, on the same footing, using the
    repository's two-sample difference bootstrap with the harness resample count and seed.
    """
    bins = sorted({int(v) for v in np.unique(arm_tiles)} | {int(v) for v in np.unique(control_tiles)})
    out = {}
    for value in bins:
        row = report.difference_bootstrap_ci((arm_tiles == value).astype(np.float64),
                                             (control_tiles == value).astype(np.float64))
        out[str(value)] = {
            "arm": float((arm_tiles == value).mean()),
            "control": float((control_tiles == value).mean()),
            "difference": row["difference"],
            "difference_ci95": row["difference_ci95"],
            "excludes_zero": row["excludes_zero"],
        }
    return out


def format_difference(name, row):
    """One comparison line: the difference and one interval on it."""
    lo, hi = row["difference_ci95"]
    proportion = abs(row["arm"]) <= 1.0 and abs(row["control"]) <= 1.0
    fmt = "{:+.4f}" if proportion else "{:+,.1f}"
    verdict = "excludes zero" if row["excludes_zero"] else "includes zero"
    return (f"{name:<20s} arm {row['arm']:>11,.4f}  control {row['control']:>11,.4f}  "
            f"diff {fmt.format(row['difference']):>11s}  "
            f"[{fmt.format(lo)}, {fmt.format(hi)}]  {verdict}")


def evaluate_run(checkpoint_path, policy_name, device):
    """Play one checkpoint through the frozen harness on the stage-2 evaluation seeds."""
    seeds = list(stage2.EVAL_SEEDS)
    assert not set(seeds) & set(REGISTERED_EVAL_SEEDS), \
        "stage-2 evaluation must not touch the registered evaluation seeds"
    policy = POLICY_LOADERS[policy_name](checkpoint_path, device=device)
    return evaluate.evaluate(policy, seeds=seeds)


def build_output(arm, policy_name, runs_dir, run_blocks, control_path=None):
    """The arm's result file: per-seed and pooled tail statistics, and the difference CIs.

    The output shape matches the shared stage-2 evaluation script's, so a reader or an
    aggregator handles both files the same way. The evaluated env-step count is carried per
    run and checked for being identical across every run on both sides of a contrast, because
    a contrast between arms at different budgets is not a matched-budget comparison and must
    not be presented as one.
    """
    arm_scores, arm_tiles = pooled_games(run_blocks)
    steps = sorted({b["env_steps"] for b in run_blocks})
    out = {
        "arm": arm,
        "stage": "2 (post-registration)",
        "note": stage2.POST_REGISTRATION_NOTE,
        "policy": policy_name,
        "policy_note": POLICY_NOTES[policy_name],
        "eval_seeds": [stage2.EVAL_SEEDS.start, stage2.EVAL_SEEDS.stop - 1],
        "eval_seed_note": SEED_NOTE,
        "budget_note": budget_note(max(steps)),
        "budget_env_steps": max(steps),
        "budget_matched_within_arm": len(steps) == 1,
        "evaluated_env_steps": steps,
        "bootstrap": {"resamples": evaluate.BOOTSTRAP_RESAMPLES,
                      "seed": evaluate.BOOTSTRAP_SEED,
                      "kind": "percentile, always on the difference between arms"},
        "runs_dir": paths.record(runs_dir),
        "runs": {f"{arm}_seed{b['seed']}": b for b in run_blocks},
        "pooled": tail.statistics(arm_scores, arm_tiles),
        "per_seed": {str(b["seed"]): b["tail"] for b in run_blocks},
    }

    if control_path:
        control_json = json.load(open(control_path))
        control_blocks = list(control_json["runs"].values())
        control_scores, control_tiles = pooled_games(control_blocks)
        control_steps = sorted({b["env_steps"] for b in control_blocks})
        out["control"] = {
            "arm": control_json["arm"],
            "policy": control_json.get("policy", "raw"),
            "source": paths.record(control_path),
            "per_seed": control_json["per_seed"],
            "evaluated_env_steps": control_steps,
        }
        out["budget_matched_against_control"] = (steps == control_steps and len(steps) == 1)
        if not out["budget_matched_against_control"]:
            out["budget_mismatch_warning"] = (
                f"BUDGETS NOT MATCHED: this arm stands at {steps} env steps and the control at "
                f"{control_steps}; the differences below are not a matched-budget comparison")
        out["vs_control"] = tail.contrast(arm_scores, arm_tiles, control_scores, control_tiles)
        out["vs_control_max_tile_bins"] = histogram_contrast(arm_tiles, control_tiles)
    return out


def plot_max_tile_distribution(arm_label, arm, control_label, control, out_path, steps):
    """Fraction of games ending at each max tile, arm against control when there is one."""
    series = [(arm_label, arm)] + ([(control_label, control)] if control is not None else [])
    bins = sorted({int(v) for _, (_, t) in series for v in np.unique(t)})
    x = np.arange(len(bins))
    width = 0.8 / len(series)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (label, (_, t)) in enumerate(series):
        ax.bar(x + i * width - 0.4 + width / 2,
               [float((t == v).mean()) for v in bins], width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in bins])
    ax.set_xlabel("max tile on the final board")
    ax.set_ylabel("fraction of games")
    ax.set_title("Stage 2 (post-registration), max-tile distribution\n"
                 f"{SEED_NOTE}; {steps:,} env steps", fontsize=9)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_reach_ladder(arm_label, arm, control_label, control, out_path, steps):
    """Share of games reaching each rung of the tail ladder, arm against control."""
    series = [(arm_label, arm)] + ([(control_label, control)] if control is not None else [])
    x = np.arange(len(tail.REACH_TILES))
    width = 0.8 / len(series)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, (label, (_, t)) in enumerate(series):
        ax.bar(x + i * width - 0.4 + width / 2,
               [float((t >= rung).mean()) for rung in tail.REACH_TILES], width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([f">= {rung}" for rung in tail.REACH_TILES])
    ax.set_ylabel("fraction of games")
    ax.set_title("Stage 2 (post-registration), tail ladder\n"
                 f"{SEED_NOTE}; {steps:,} env steps", fontsize=9)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def cmd_eval(args):
    runs_dir = os.path.normpath(os.path.expanduser(args.runs_dir))
    runs = find_runs(runs_dir)
    if not runs:
        raise SystemExit(f"no {'{name}'}_seed{'{n}'} runs with checkpoints under {runs_dir}")
    if args.seeds:
        runs = [(seed, path) for seed, path in runs if seed in args.seeds]
        if not runs:
            raise SystemExit(f"none of the seeds {args.seeds} are under {runs_dir}")

    device = args.device or get_device()
    out_path = args.out or os.path.join(STAGE2_DIR, f"{args.arm}_eval.json")
    print(f"stage 2, post-registration: arm {args.arm}, {len(runs)} runs, "
          f"{args.policy} acting rule", flush=True)
    print(POLICY_NOTES[args.policy], flush=True)
    print(SEED_NOTE, flush=True)

    run_blocks = []
    for seed, run_dir in runs:
        path = select_checkpoint(run_dir, at_steps=args.at_steps)
        steps = env_steps_of(path)
        print(f"evaluating {args.arm} seed {seed} at {steps:,} env steps ...", flush=True)
        start = time.perf_counter()
        metrics = evaluate_run(path, args.policy, device)
        wall = time.perf_counter() - start
        block = {
            "arm": args.arm,
            "seed": seed,
            "policy": args.policy,
            "checkpoint": paths.record(path, base=runs_dir),
            "env_steps": steps,
            "wall_seconds": wall,
            "tail": tail.statistics(metrics["scores"], metrics["max_tiles"]),
            "metrics": metrics,
        }
        run_blocks.append(block)
        stats = block["tail"]
        print(f"  P(>=2048)={stats['p_reach_2048']:.4f}  P(>=4096)={stats['p_reach_4096']:.4f}  "
              f"p90={stats['score_p90']:,.0f}  p99={stats['score_p99']:,.0f}  "
              f"mean={stats['mean_score']:,.0f}  ({wall / 60:.1f} min)", flush=True)

    out = build_output(args.arm, args.policy, runs_dir, run_blocks, control_path=args.control)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=_json_default)

    print(f"\n{out['budget_note']}", flush=True)
    pooled = out["pooled"]
    print(f"pooled over {pooled['n_games']:,} games ({len(run_blocks)} training seeds x "
          f"{len(list(stage2.EVAL_SEEDS)):,} games), {SEED_NOTE}", flush=True)
    for name in tail.STAT_NAMES:
        print(f"  {name:<16s} {pooled[name]:>12,.4f}", flush=True)
    for seed, stats in out["per_seed"].items():
        print(f"  seed {seed}: P(>=2048)={stats['p_reach_2048']:.4f}  "
              f"P(>=4096)={stats['p_reach_4096']:.4f}  mean={stats['mean_score']:,.0f}", flush=True)

    control_pooled = None
    control_label = "control"
    if "vs_control" in out:
        control_label = out["control"]["arm"]
        control_blocks = list(json.load(open(args.control))["runs"].values())
        control_pooled = pooled_games(control_blocks)
        if out.get("budget_mismatch_warning"):
            print("\n" + out["budget_mismatch_warning"], flush=True)
        print(f"\n{args.arm} minus {control_label}, {evaluate.BOOTSTRAP_RESAMPLES:,} percentile "
              "bootstrap resamples, interval on the difference:", flush=True)
        for name in tail.STAT_NAMES:
            print("  " + format_difference(name, out["vs_control"][name]), flush=True)
        for value, row in out["vs_control_max_tile_bins"].items():
            print("  " + format_difference(f"max_tile_{value}", row), flush=True)

    os.makedirs(args.figures_dir, exist_ok=True)
    arm_pooled = pooled_games(run_blocks)
    tile_fig = os.path.join(args.figures_dir, f"{args.arm}_max_tile_distribution.png")
    ladder_fig = os.path.join(args.figures_dir, f"{args.arm}_tail_ladder.png")
    plot_max_tile_distribution(args.arm, arm_pooled, control_label, control_pooled, tile_fig,
                               out["budget_env_steps"])
    plot_reach_ladder(args.arm, arm_pooled, control_label, control_pooled, ladder_fig,
                      out["budget_env_steps"])
    print(f"\nWrote {out_path}\nWrote {tile_fig}\nWrote {ladder_fig}")


# ------------------------------------------------------------------------------ main

def main():
    parser = argparse.ArgumentParser(
        description="Stage-2 symmetry-augmentation arm: training, and orbit-averaged evaluation.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train one seed of the symmetry-augmentation arm")
    p_train.add_argument("--seed", type=int, required=True,
                         help=f"training seed; the agreed design uses {TRAINING_SEEDS}")
    p_train.add_argument("--steps", type=int, default=stage2.BUDGET_ENV_STEPS)
    p_train.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR)
    p_train.add_argument("--log", default=None)
    p_train.add_argument("--resume", action="store_true")
    p_train.add_argument("--n-envs", type=int, default=None)
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("eval", help="evaluate an arm on the fresh spawn seeds")
    p_eval.add_argument("--arm", required=True, help="arm label, e.g. symmetry_orbit")
    p_eval.add_argument("--runs-dir", required=True, help="directory holding {name}_seed{n} runs")
    p_eval.add_argument("--policy", default="orbit", choices=sorted(POLICY_LOADERS))
    p_eval.add_argument("--seeds", type=int, nargs="*", default=None,
                        help="training seeds to evaluate; every run in the directory by default")
    p_eval.add_argument("--at-steps", type=int, default=None,
                        help="evaluate the checkpoint at this exact env step instead of each "
                             "run's last one, so two arms can be matched below the budget")
    p_eval.add_argument("--control", default=None,
                        help="control arm's eval json; adds intervals on the difference")
    p_eval.add_argument("--out", default=None, help="default results/stage2/{arm}_eval.json")
    p_eval.add_argument("--figures-dir", default=FIGURES_DIR)
    p_eval.add_argument("--device", default=None)
    p_eval.set_defaults(func=cmd_eval)

    p_steps = sub.add_parser("steps", help="checkpoint steps per run and the highest common one")
    p_steps.add_argument("run_dirs", nargs="+")
    p_steps.set_defaults(func=cmd_steps)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
