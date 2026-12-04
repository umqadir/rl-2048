"""Bootstrap intervals on learned-agent minus scripted-baseline mean score.

Example:
  python scripts/12_baseline_contrasts.py

Supplementary and not pre-registered (added 2026-07-25). The pre-registered protocol asks
for a mean score and a CI per agent; it does not ask for an interval on the gap between two
agents. The write-up nonetheless compares the learned policies to the search baselines, and
a comparison stated as a ranking needs an interval on the difference: two overlapping
single-agent CIs are not a test, and a point estimate alone cannot say whether the ordering
would survive a rerun.

Reads only committed artifacts (results/baselines.json and results/agents_eval.json), so it
can be re-run without any checkpoint. Writes results/baseline_contrasts.json holding, for
every scripted baseline, the difference against each algorithm's pooled games and against
the single winning run selected by the frozen rule (highest mean eval score). No number
here changes any pre-registered result.
"""

import argparse
import json
import os

import numpy as np

from rl2048 import paths
from rl2048 import report

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")


def pooled_scores(agent_evals):
    """Every algorithm's pooled per-game scores, concatenated across its seeds in seed order."""
    by_algo = {}
    for entry in agent_evals.values():
        by_algo.setdefault(entry["algo"], []).append(entry)
    return {algo: np.concatenate([np.asarray(e["metrics"]["scores"], dtype=np.float64)
                                  for e in sorted(entries, key=lambda e: e["seed"])])
            for algo, entries in by_algo.items()}


def winning_run(agent_evals):
    """The run the pre-registration selects for interpretability: highest mean eval score.

    The mean is recomputed from the run's per-game scores rather than read from the stored
    summary, so the selection uses the same arrays every other number here comes from.
    """
    scores = {name: np.asarray(entry["metrics"]["scores"], dtype=np.float64)
              for name, entry in agent_evals.items()}
    name = max(scores, key=lambda k: scores[k].mean())
    return name, scores[name]


def main():
    parser = argparse.ArgumentParser(description="Agent-minus-baseline score differences with CIs.")
    parser.add_argument("--baselines", default=os.path.join(RESULTS_DIR, "baselines.json"))
    parser.add_argument("--agents", default=os.path.join(RESULTS_DIR, "agents_eval.json"))
    parser.add_argument("--out", default=os.path.join(RESULTS_DIR, "baseline_contrasts.json"))
    args = parser.parse_args()

    baselines = report.load_json(args.baselines)
    agent_evals = report.load_json(args.agents)
    if not baselines or not agent_evals:
        raise SystemExit("need both results/baselines.json and results/agents_eval.json")

    pooled = pooled_scores(agent_evals)
    win_name, win_scores = winning_run(agent_evals)

    contrasts = {}
    for label, scores in list(pooled.items()) + [(win_name, win_scores)]:
        contrasts[label] = {
            name: report.difference_bootstrap_ci(scores, np.asarray(metrics["scores"], dtype=np.float64))
            for name, metrics in baselines.items()
        }

    out = {
        "sources": {"baselines": paths.record(args.baselines, root=ROOT),
                    "agents_eval": paths.record(args.agents, root=ROOT)},
        "note": ("supplementary, not pre-registered (2026-07-25); two-sample percentile bootstrap "
                 "on the difference of mean scores, same resample count and seed as the harness"),
        "winning_run": win_name,
        "contrasts": contrasts,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)

    for label, rows in contrasts.items():
        for name, row in rows.items():
            lo, hi = row["difference_ci95"]
            verdict = "excludes zero" if row["excludes_zero"] else "includes zero"
            print(f"{label:>12s} - {name:<14s} {row['difference']:+10.1f}  "
                  f"[{lo:+.0f}, {hi:+.0f}]  {verdict}")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
