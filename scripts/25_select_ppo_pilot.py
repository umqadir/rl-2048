"""Apply the PPO pilot selection rule in docs/PPO_PILOTS.md to the pilot logs.

Example:
  python scripts/25_select_ppo_pilot.py

Window: logged records with env_steps in (4,500,000, 5,000,000 + one update]. Per pilot:
mean rolling training score and mean policy entropy over the window. Reference: the same
window in the committed main PPO logs (results/train_logs/ppo_seed*.jsonl).

Eligible: the pilot reached 5,000,000 env steps; window entropy >= 0.50 nats; window
score above the highest reference seed's window score. Selected: the eligible pilot with
the highest window score; none if no pilot is eligible. Writes
results/pilots/selection.json.
"""

import json
import os

import numpy as np

from rl2048 import paths
from rl2048 import report

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")

TARGET = 5_000_000
WINDOW_START = 4_500_000
UPDATE_STEPS = 512 * 64
MIN_ENTROPY = 0.50


def window_stats(records):
    window = [r for r in records
              if WINDOW_START < r["env_steps"] <= TARGET + UPDATE_STEPS
              and r.get("mean_score_recent_completed_games") is not None]
    if not window:
        return None
    return {
        "n_records": len(window),
        "env_steps_last": records[-1]["env_steps"],
        "window_mean_score": float(np.mean([r["mean_score_recent_completed_games"]
                                            for r in window])),
        "window_mean_entropy": float(np.mean([r["entropy"] for r in window])),
        "window_mean_approx_kl": float(np.mean([r["approx_kl"] for r in window])),
        "window_mean_clip_frac": float(np.mean([r["clip_frac"] for r in window])),
    }


def main():
    main_logs = os.path.join(RESULTS_DIR, "train_logs")
    pilot_logs = os.path.join(RESULTS_DIR, "pilots")
    reference = {f"ppo_seed{seed}": window_stats(records)
                 for (algo, seed), records in sorted(report.load_training_logs(main_logs).items())
                 if algo == "ppo"}
    bar = max(r["window_mean_score"] for r in reference.values())

    pilots = {}
    for (name, seed), records in sorted(report.load_training_logs(pilot_logs).items()):
        stats = window_stats(records) or {"env_steps_last": records[-1]["env_steps"]}
        reached = records[-1]["env_steps"] >= TARGET
        stats["eligible"] = bool(reached and "window_mean_score" in stats
                                 and stats["window_mean_entropy"] >= MIN_ENTROPY
                                 and stats["window_mean_score"] > bar)
        pilots[f"{name}_seed{seed}"] = stats

    eligible = {k: v for k, v in pilots.items() if v["eligible"]}
    selected = max(eligible, key=lambda k: eligible[k]["window_mean_score"]) if eligible else None
    result = {
        "sources": {"pilots": paths.record(pilot_logs, root=ROOT),
                    "reference": paths.record(main_logs, root=ROOT)},
        "rule": {"window": [WINDOW_START, TARGET + UPDATE_STEPS], "min_entropy": MIN_ENTROPY,
                 "score_bar": bar, "score_bar_source": "max reference window_mean_score"},
        "reference": reference,
        "pilots": pilots,
        "selected": selected,
    }
    os.makedirs(pilot_logs, exist_ok=True)
    out_path = os.path.join(pilot_logs, "selection.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(f"wrote {out_path}")
    print(f"score bar {bar:,.0f}; entropy bar {MIN_ENTROPY}")
    for name, s in {**reference, **pilots}.items():
        if "window_mean_score" in s:
            print(f"{name:<16s} score {s['window_mean_score']:>8,.0f}  "
                  f"entropy {s['window_mean_entropy']:.3f}  kl {s['window_mean_approx_kl']:.4f}  "
                  f"clip_frac {s['window_mean_clip_frac']:.3f}  eligible {s.get('eligible', '-')}")
        else:
            print(f"{name:<16s} reached {s['env_steps_last']:,} env steps; no window records")
    print(f"selected: {selected}")


if __name__ == "__main__":
    main()
