"""PPO optimization diagnostics at fixed env-step milestones, from the committed logs.

Example:
  python scripts/22_ppo_training_diagnostics.py

Reads results/train_logs/ppo_seed*.jsonl through report.load_training_logs (records
superseded by a resume dropped, as everywhere else) and takes, per seed and milestone, the
logged record nearest the milestone, the same rule scripts/11_derive_interp_aggregates.py
uses. Quantities: policy entropy (nats), approx_kl, clip_frac, grad_norm (mean pre-clip
norm over the update's minibatch steps), value_loss, mean episode length and the rolling
training score; per run also the first update's grad_norm and the share of updates after
1M steps whose grad_norm exceeds the frozen max_grad_norm (5.0). Writes
results/ppo_training_diagnostics.json and prints the table RESULTS.md quotes.
"""

import json
import os

from rl2048 import paths
from rl2048 import report

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")

MILESTONES = (500_000, 2_000_000, 10_000_000, 50_000_000)
FIELDS = ("entropy", "approx_kl", "clip_frac", "grad_norm", "value_loss",
          "mean_episode_length", "mean_score_recent_completed_games")
MAX_GRAD_NORM = 5.0


def diagnostics(logs_dir):
    out = {}
    for (algo, seed), records in sorted(report.load_training_logs(logs_dir).items()):
        if algo != "ppo":
            continue
        rows = []
        for target in MILESTONES:
            record = min(records, key=lambda r: abs(r["env_steps"] - target))
            rows.append({"milestone": target, "env_steps": record["env_steps"],
                         **{key: record[key] for key in FIELDS}})
        late = [r["grad_norm"] for r in records if r["env_steps"] > 1_000_000]
        out[f"ppo_seed{seed}"] = {
            "milestones": rows,
            "first_update_grad_norm": records[0]["grad_norm"],
            "share_after_1M_grad_norm_above_max": sum(g > MAX_GRAD_NORM for g in late) / len(late),
        }
    return out


def main():
    logs_dir = os.path.join(RESULTS_DIR, "train_logs")
    result = {
        "source": paths.record(logs_dir, root=ROOT),
        "rule": "logged record nearest each milestone, superseded records dropped",
        "milestones": list(MILESTONES),
        "runs": diagnostics(logs_dir),
    }
    out_path = os.path.join(RESULTS_DIR, "ppo_training_diagnostics.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(f"wrote {out_path}")
    print("| run | env steps | entropy (nats) | approx_kl | clip_frac | training score |")
    print("|---|---:|---:|---:|---:|---:|")
    for run, entry in result["runs"].items():
        for r in entry["milestones"]:
            print(f"| {run.replace('_seed', ' seed ')} | {r['env_steps']:,} | {r['entropy']:.2f} | "
                  f"{r['approx_kl']:.4f} | {r['clip_frac']:.3f} | "
                  f"{r['mean_score_recent_completed_games']:,.0f} |")


if __name__ == "__main__":
    main()
