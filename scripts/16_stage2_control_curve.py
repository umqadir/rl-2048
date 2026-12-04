"""Stage-2 control against the stage-1 runs over the same first 8,000,000 env steps.

Example:
  python scripts/16_stage2_control_curve.py

Stage 2, post-registration. This reads the committed stage-1 training logs and does not
write, revise or reinterpret any stage-1 number; the frozen stage-1 comparison stands as
reported. Output goes to results/stage2/ and results/figures/stage2/.

The stage-2 arms are compared against a control trained at 8,000,000 environment steps
rather than the registered 50,000,000, so the control's standing rests on one premise: that
it is the registered recipe, just stopped early. This script checks the premise from the
training logs by putting the control's curve next to the three stage-1 TD runs over the
range they share, 0 to 8,000,000 steps, and reporting the last logged training score at or
below the budget for each.

The check is a comparison of training-log score, which is a running mean over the last 200
completed games under an epsilon-greedy policy, not the evaluation number. It cannot stand
in for the evaluation, which is scripts/15_stage2_tail_eval.py on fresh spawn seeds 3000 to
3999.

It also cannot be read as "the control is stage 1 stopped early", because one registered
hyperparameter is a fraction of the budget rather than a step count: eps_fraction=0.5
anneals epsilon to zero over the first half of whatever budget is given. At 8,000,000 steps
the control is therefore fully greedy from 4,000,000 on, while a stage-1 run at the same
step count is still exploring. The logged epsilon at the budget is recorded beside each
score so that the difference in training score is read against the policy that produced it.

The plotted records pass through rl2048.report.drop_refilling_window, the display rule the
stage-1 training-curve figure uses, so the two curves are drawn under the same rule. The
reported numbers are read from the logs as logged.
"""

import argparse
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")  # figures are written to disk, never shown, so no GUI backend

import matplotlib.pyplot as plt
import numpy as np

from rl2048 import paths
from rl2048 import report
from rl2048 import stage2

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
STAGE2_DIR = os.path.join(RESULTS_DIR, "stage2")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures", "stage2")

SCORE_KEY = "mean_score_recent_completed_games"


def load_log(path):
    """The JSONL records of one training run, superseded records dropped."""
    with open(path) as f:
        records = [json.loads(line) for line in f if line.strip()]
    return report._drop_superseded(records)


def curve(records, budget):
    """(env_steps, score) of the records at or below the budget that carry a score."""
    points = [(r["env_steps"], r[SCORE_KEY]) for r in records
              if r["env_steps"] <= budget and r.get(SCORE_KEY) is not None]
    if not points:
        return np.empty(0), np.empty(0)
    steps, scores = zip(*points)
    return np.asarray(steps, dtype=np.int64), np.asarray(scores, dtype=np.float64)


def at_budget(records, budget):
    """The last logged score at or below the budget, the step, and the epsilon in force.

    Epsilon is carried because the training score is a mean over games played under it, and
    the two groups are at different points of their own anneal at the same step count.
    """
    steps, scores = curve(records, budget)
    if steps.size == 0:
        return None
    last_step = int(steps[-1])
    epsilon = None
    for record in records:
        if record["env_steps"] == last_step and record.get("epsilon") is not None:
            epsilon = float(record["epsilon"])
    return {"env_steps": last_step, "train_score": float(scores[-1]), "epsilon": epsilon}


def main():
    parser = argparse.ArgumentParser(
        description="Stage-2 control training curve against the stage-1 TD runs to 8,000,000 steps.")
    parser.add_argument("--stage2-logs", default=os.path.join(STAGE2_DIR, "train_logs"))
    parser.add_argument("--stage1-logs", default=os.path.join(RESULTS_DIR, "train_logs"))
    parser.add_argument("--out", default=os.path.join(STAGE2_DIR, "control_budget_check.json"))
    parser.add_argument("--figures-dir", default=FIGURES_DIR)
    args = parser.parse_args()

    budget = stage2.BUDGET_ENV_STEPS
    control_logs = sorted(glob.glob(os.path.join(args.stage2_logs, "td_control_seed*.jsonl")))
    stage1_logs = sorted(glob.glob(os.path.join(args.stage1_logs, "td_seed*.jsonl")))
    if not control_logs:
        raise SystemExit(f"no control training logs under {args.stage2_logs}")

    def label_of(path):
        return re.sub(r"\.jsonl$", "", os.path.basename(path))

    control = {label_of(p): load_log(p) for p in control_logs}
    stage1 = {label_of(p): load_log(p) for p in stage1_logs}

    out = {
        "note": stage2.POST_REGISTRATION_NOTE,
        "what_this_is": ("training-log score of the stage-2 control against the stage-1 TD runs "
                         "over the first 8,000,000 env steps; a check that the control is the "
                         "registered recipe stopped early, not an evaluation number"),
        "budget_env_steps": budget,
        "sources": {"stage2": [paths.record(p) for p in control_logs],
                    "stage1": [paths.record(p) for p in stage1_logs]},
        "at_budget": {
            "stage2_control": {name: at_budget(records, budget) for name, records in control.items()},
            "stage1_td": {name: at_budget(records, budget) for name, records in stage1.items()},
        },
    }

    for group, rows in out["at_budget"].items():
        for name, row in rows.items():
            if row is None:
                print(f"{group:>14s} {name:<18s} no logged score at or below the budget")
            else:
                epsilon = "n/a" if row["epsilon"] is None else f"{row['epsilon']:.4f}"
                print(f"{group:>14s} {name:<18s} {row['env_steps']:>10,} steps  "
                      f"train score {row['train_score']:>10,.0f}  epsilon {epsilon:>6s}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)

    os.makedirs(args.figures_dir, exist_ok=True)
    figure_path = os.path.join(args.figures_dir, "control_training_curve.png")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for name, records in stage1.items():
        steps, scores = curve(report.drop_refilling_window(records), budget)
        ax.plot(steps, scores, color="0.6", linewidth=1.0,
                label="stage-1 TD (registered, 3 seeds)" if name.endswith("seed0") else None)
    for name, records in control.items():
        steps, scores = curve(report.drop_refilling_window(records), budget)
        ax.plot(steps, scores, linewidth=1.4, label=f"stage-2 control {name[-6:]}")
    ax.set_xlabel("environment steps")
    ax.set_ylabel("training score (mean of last 200 completed games)")
    ax.set_title("Stage 2 (post-registration): control against the stage-1 recipe\n"
                 f"first {budget:,} env steps; evaluation is separate, on fresh spawn "
                 "seeds 3000 to 3999", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)

    print(f"\nWrote {args.out}\nWrote {figure_path}")


if __name__ == "__main__":
    main()
