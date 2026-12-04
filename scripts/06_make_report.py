"""Build the headline comparison table and the figures from whatever results exist.

Example:
  python scripts/06_make_report.py
  python scripts/06_make_report.py --train-logs ~/ml-data/rl-2048/pilot

Reads results/baselines.json, results/agents_eval.json and the training JSONL logs, writes
results/comparison.json and the figures under results/figures/, and prints the table. Every
number comes from those files.

Missing agent results are fine: with none, this prints the baselines alone, which is how it
can be run and checked before any agent has finished training.
"""

import argparse
import os

from rl2048 import report

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")


def main():
    parser = argparse.ArgumentParser(description="Aggregate results into a table and figures.")
    parser.add_argument("--baselines", default=os.path.join(RESULTS_DIR, "baselines.json"))
    parser.add_argument("--agents", default=os.path.join(RESULTS_DIR, "agents_eval.json"))
    parser.add_argument("--ppo-sampled", default=os.path.join(RESULTS_DIR, "ppo_sampled_eval.json"),
                        help="supplementary sampled-action PPO eval; skipped when absent")
    parser.add_argument("--train-logs", default=os.path.join(RESULTS_DIR, "train_logs"))
    parser.add_argument("--out-dir", default=RESULTS_DIR)
    parser.add_argument("--figures-dir", default=None,
                        help="defaults to {out-dir}/figures")
    args = parser.parse_args()

    tidy, text, figures = report.write_report(
        baselines_path=args.baselines,
        agents_path=args.agents,
        logs_dir=args.train_logs,
        out_dir=args.out_dir,
        figures_dir=args.figures_dir,
        sampled_path=args.ppo_sampled,
        root=ROOT,
    )

    print(text)
    print()
    print(f"Wrote {os.path.join(args.out_dir, 'comparison.json')}")
    for name, path in figures.items():
        print(f"Wrote {path}")
    if not tidy["agents"]:
        print("\n(No agent evaluations yet: run scripts/05_eval_agents.py once runs exist.)")


if __name__ == "__main__":
    main()
