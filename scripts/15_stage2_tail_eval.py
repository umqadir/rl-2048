"""Stage-2 evaluation: the frozen harness on fresh spawn seeds, reported at the tail.

Example:
  python scripts/15_stage2_tail_eval.py --arm control \\
      --runs-dir ~/ml-data/rl-2048/stage2/control

  python scripts/15_stage2_tail_eval.py --arm symmetry \\
      --runs-dir ~/ml-data/rl-2048/stage2/symmetry \\
      --control results/stage2/control_eval.json

Stage 2, post-registration. The registered stage-1 comparison is untouched: this writes only
under results/stage2/ and results/figures/stage2/, and reads nothing the registered analysis
depends on.

Evaluation seeds are 3000 to 3999, fresh, never the registered 0 to 999, and never seen by a
stage-2 agent in training. The set comes from rl2048.stage2.EVAL_SEEDS rather than from an
argument, so no invocation of this script can quietly evaluate on the registered seeds.

Play is the frozen harness unchanged: rl2048.evaluate.evaluate over per-game spawn seeds, with
the deterministic greedy one-ply TD policy from rl2048.agents.load_td_policy, which scores each
legal action by r / reward_scale + V(afterstate) and takes the argmax. Statistics and intervals
come from rl2048.stage2.tail. Every arm goes through this one path, so the arms are comparable
by construction and cannot differ from each other by anything in the evaluation.

The script is arm-agnostic. It walks a runs directory for {name}_seed{n} directories, takes each
run's final step-named checkpoint, and pools the arm's games across its training seeds. Passing
--control adds a percentile bootstrap interval on the arm-minus-control difference of every
reported statistic, including each max-tile bin; a comparison is never stated as two single-arm
intervals. Run it without --control for the control arm itself, or when the control arm does not
exist yet.

Reported statistics are the tail ones, since tail play is what the stage-2 arms are about:
P(>= 2048), P(>= 4096), P(>= 8192), P(>= 16384), the max-tile distribution, and the 90th and
99th score percentiles, with mean and median as context only. Per-seed values sit beside every
pooled number.

The comparison is budget-limited. Every stage-2 arm trains for 8,000,000 environment steps,
16 percent of the registered 50,000,000, because two arms at two seeds each at the registered
budget would take about 122 hours on this machine. Absolute numbers here are not estimates of
50,000,000-step performance, and the reduced budget also shortens the epsilon anneal, so they
are not a stage-1 run stopped early either. Only the arm-minus-control difference, which
holds both fixed, is interpretable.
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
from rl2048.model import get_device
from rl2048.stage2 import tail

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
STAGE2_DIR = os.path.join(RESULTS_DIR, "stage2")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures", "stage2")

# The registered stage-1 evaluation seeds. Named here only so the disjointness check below
# tests a set rather than a comment; no stage-2 number is ever produced on them.
REGISTERED_EVAL_SEEDS = range(1000)

SEED_NOTE = (f"evaluated on fresh spawn seeds {stage2.EVAL_SEEDS.start} to "
             f"{stage2.EVAL_SEEDS.stop - 1}, never the registered "
             f"{REGISTERED_EVAL_SEEDS.start} to {REGISTERED_EVAL_SEEDS.stop - 1}")
BUDGET_NOTE = (f"budget-limited: every stage-2 arm trains for {stage2.BUDGET_ENV_STEPS:,} env "
               f"steps, {stage2.BUDGET_ENV_STEPS / stage2.STAGE1_BUDGET_ENV_STEPS:.0%} of the "
               "registered stage-1 budget; absolute numbers are not estimates of "
               f"{stage2.STAGE1_BUDGET_ENV_STEPS:,}-step performance")

_RUN_NAME = re.compile(r"^(?P<name>[A-Za-z0-9]+)_seed(?P<seed>\d+)$")


def find_runs(runs_dir):
    """Every {name}_seed{n} directory under runs_dir holding a step-named checkpoint."""
    runs = []
    for path in sorted(glob.glob(os.path.join(runs_dir, "*"))):
        match = _RUN_NAME.match(os.path.basename(path))
        if not match or not os.path.isdir(path):
            continue
        checkpoints = sorted(glob.glob(os.path.join(path, "ckpt_*.pt")))
        if checkpoints:
            runs.append((int(match.group("seed")), checkpoints))
    return sorted(runs)


def env_steps_of(path):
    """The env-step count a checkpoint filename encodes."""
    return int(re.search(r"ckpt_(\d+)\.pt$", os.path.basename(path)).group(1))


def evaluate_run(checkpoint_path, device):
    """Play one run's checkpoint through the frozen harness on the stage-2 evaluation seeds."""
    seeds = list(stage2.EVAL_SEEDS)
    assert not set(seeds) & set(REGISTERED_EVAL_SEEDS), \
        "stage-2 evaluation must not touch the registered evaluation seeds"
    policy = agents.load_td_policy(checkpoint_path, device=device)
    return evaluate.evaluate(policy, seeds=seeds)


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
    what the design asks for, the full max-tile distribution, on the same footing. A bin's
    fraction is the mean of its 0/1 indicator, so the repository's existing two-sample
    difference bootstrap computes it with the harness resample count and seed.
    """
    bins = sorted({int(v) for v in np.unique(arm_tiles)}
                  | {int(v) for v in np.unique(control_tiles)})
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


def plot_max_tile_distribution(arm_label, arm, control_label, control, out_path):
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
                 f"{SEED_NOTE}; {stage2.BUDGET_ENV_STEPS:,} env steps", fontsize=9)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_score_tail(arm_label, arm, control_label, control, out_path):
    """Score quantile function over the upper half, where a tail effect would show."""
    series = [(arm_label, arm)] + ([(control_label, control)] if control is not None else [])
    grid = np.linspace(0.5, 0.999, 200)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for label, (s, _) in series:
        ax.plot(grid * 100, np.quantile(s, grid), label=label)
    for percentile in tail.SCORE_PERCENTILES:
        ax.axvline(percentile, color="0.7", linewidth=0.8, linestyle="--")
    ax.set_xlabel("score percentile")
    ax.set_ylabel("score")
    ax.set_title("Stage 2 (post-registration), upper score quantiles\n"
                 f"{SEED_NOTE}; {stage2.BUDGET_ENV_STEPS:,} env steps", fontsize=9)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Stage-2 tail evaluation on fresh spawn seeds, with difference intervals.")
    parser.add_argument("--arm", required=True, help="arm label, e.g. control or symmetry")
    parser.add_argument("--runs-dir", required=True, help="directory holding {name}_seed{n} runs")
    parser.add_argument("--out", default=None, help="default results/stage2/{arm}_eval.json")
    parser.add_argument("--control", default=None,
                        help="control arm's eval json; adds intervals on the difference")
    parser.add_argument("--figures-dir", default=FIGURES_DIR)
    parser.add_argument("--device", default=None,
                        help="torch device, defaults to MPS when available")
    args = parser.parse_args()

    out_path = args.out or os.path.join(STAGE2_DIR, f"{args.arm}_eval.json")
    runs_dir = os.path.expanduser(args.runs_dir)
    runs = find_runs(runs_dir)
    if not runs:
        raise SystemExit(f"no {'{name}'}_seed{'{n}'} runs with checkpoints under {runs_dir}")

    device = args.device or get_device()
    print(f"stage 2, post-registration: arm {args.arm}, {len(runs)} runs", flush=True)
    print(SEED_NOTE, flush=True)
    print(BUDGET_NOTE, flush=True)

    run_blocks = []
    for seed, checkpoints in runs:
        path = sorted(checkpoints)[-1]
        steps = env_steps_of(path)
        print(f"evaluating {args.arm} seed {seed} at {steps:,} env steps ...", flush=True)
        start = time.perf_counter()
        metrics = evaluate_run(path, device)
        wall = time.perf_counter() - start
        block = {
            "arm": args.arm,
            "seed": seed,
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

    arm_scores, arm_tiles = pooled_games(run_blocks)

    out = {
        "arm": args.arm,
        "stage": "2 (post-registration)",
        "note": stage2.POST_REGISTRATION_NOTE,
        "eval_seeds": [stage2.EVAL_SEEDS.start, stage2.EVAL_SEEDS.stop - 1],
        "eval_seed_note": SEED_NOTE,
        "budget_note": BUDGET_NOTE,
        "budget_env_steps": stage2.BUDGET_ENV_STEPS,
        "bootstrap": {"resamples": evaluate.BOOTSTRAP_RESAMPLES,
                      "seed": evaluate.BOOTSTRAP_SEED,
                      "kind": "percentile, always on the difference between arms"},
        "runs_dir": paths.record(runs_dir),
        "runs": {f"{args.arm}_seed{b['seed']}": b for b in run_blocks},
        "pooled": tail.statistics(arm_scores, arm_tiles),
        "per_seed": {str(b["seed"]): b["tail"] for b in run_blocks},
    }

    control_pooled = None
    control_label = "control"
    if args.control:
        control_json = json.load(open(args.control))
        control_scores, control_tiles = pooled_games(list(control_json["runs"].values()))
        control_pooled = (control_scores, control_tiles)
        control_label = control_json["arm"]
        out["control"] = {"arm": control_label,
                          "source": paths.record(args.control),
                          "per_seed": control_json["per_seed"]}
        out["vs_control"] = tail.contrast(arm_scores, arm_tiles, control_scores, control_tiles)
        out["vs_control_max_tile_bins"] = histogram_contrast(arm_tiles, control_tiles)

        print(f"\n{args.arm} minus {control_label}, {evaluate.BOOTSTRAP_RESAMPLES:,} "
              "percentile bootstrap resamples, interval on the difference:", flush=True)
        for name in tail.STAT_NAMES:
            print("  " + format_difference(name, out["vs_control"][name]), flush=True)
        for value, row in out["vs_control_max_tile_bins"].items():
            print("  " + format_difference(f"max_tile_{value}", row), flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    os.makedirs(args.figures_dir, exist_ok=True)
    tile_fig = os.path.join(args.figures_dir, f"{args.arm}_max_tile_distribution.png")
    score_fig = os.path.join(args.figures_dir, f"{args.arm}_score_tail.png")
    plot_max_tile_distribution(args.arm, (arm_scores, arm_tiles),
                               control_label, control_pooled, tile_fig)
    plot_score_tail(args.arm, (arm_scores, arm_tiles), control_label, control_pooled, score_fig)

    pooled = out["pooled"]
    print(f"\npooled over {pooled['n_games']:,} games "
          f"({len(run_blocks)} training seeds x {len(list(stage2.EVAL_SEEDS)):,} games), "
          f"{SEED_NOTE}", flush=True)
    for name in tail.STAT_NAMES:
        per_seed = "  ".join(f"seed {b['seed']}: {b['tail'][name]:,.4f}" for b in run_blocks)
        print(f"  {name:<16s} {pooled[name]:>12,.4f}   ({per_seed})", flush=True)
    print(f"  max-tile histogram {pooled['max_tile_histogram']}", flush=True)
    print(f"\nWrote {out_path}\nWrote {tile_fig}\nWrote {score_fig}")


if __name__ == "__main__":
    main()
