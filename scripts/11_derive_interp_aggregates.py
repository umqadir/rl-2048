"""Derive the aggregate numbers the write-up quotes from committed artifacts.

Example:
  python scripts/11_derive_interp_aggregates.py

Everything here is pure aggregation of files earlier pipeline stages wrote: the training
logs (results/train_logs/*.jsonl) and the interpretability records (results/interp/*.json).
Nothing is measured, trained, or intervened on. The point of the script is traceability:
RESULTS.md quotes training-curve milestones, the H1 longitudinal trend, and the H1
position-subset and per-cell localization at coarser granularity than the raw records, and those
derived numbers should come from a committed pipeline output rather than from an ad hoc
console session. Output: results/derived_aggregates.json.

It also redraws the H1 per-cell localization figure, which is a pure function of
results/interp/h1_equivariance.json and so is the one interpretability figure that can be
rebuilt without the trained weights. scripts/08_run_interp.py draws the same figure through
the same function during a full run; this is the path that works from the repository alone.
"""

import json
import os
import re
from collections import defaultdict

import numpy as np

from rl2048 import paths
from rl2048 import report
from rl2048.interp import figures

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")

# The env-step milestones RESULTS.md tabulates. "end" is the last logged record.
MILESTONES = (5_000_000, 10_000_000, 25_000_000, 40_000_000)

_CKPT_STEPS = re.compile(r"ckpt_(\d+)\.pt$")


def training_milestones(logs_dir):
    """Rolling-mean training score nearest each milestone, per run, plus the final record.

    Uses report.load_training_logs, so records superseded by a mid-training resume are
    dropped exactly as they are in the training-curve figure.
    """
    out = {}
    for (algo, seed), records in sorted(report.load_training_logs(logs_dir).items()):
        rows = [(r["env_steps"], r.get("mean_score_recent_completed_games"))
                for r in records if r.get("mean_score_recent_completed_games") is not None]
        entry = {}
        for target in MILESTONES:
            steps, score = min(rows, key=lambda sv: abs(sv[0] - target))
            entry[f"at_{target}"] = {"env_steps": steps, "rolling_mean_score": score}
        steps, score = rows[-1]
        entry["at_end"] = {"env_steps": steps, "rolling_mean_score": score}
        out[f"{algo}_seed{seed}"] = entry
    return out


def h1_longitudinal(h1):
    """Mean equivariance metric over the seven non-identity elements, per checkpoint."""
    by_ckpt = defaultdict(list)
    for record in h1["longitudinal"]:
        if record["element"] != "identity":
            by_ckpt[record["checkpoint"]].append(record)
    rows = []
    for ckpt, records in by_ckpt.items():
        steps = int(_CKPT_STEPS.search(ckpt).group(1))
        row = {"env_steps": steps}
        for key in ("decision_agreement", "decision_agreement_tie_tolerant",
                    "value_spearman", "mean_kl"):
            values = [r[key] for r in records if r.get(key) is not None]
            if values:
                row[key + "_mean_non_identity"] = float(np.mean(values))
        rows.append(row)
    return sorted(rows, key=lambda r: r["env_steps"])


def h1_subset_localization(h1):
    """Mean recovered fraction over the seven elements, per D4 orbit and layer."""
    agg = defaultdict(list)
    for record in h1["localization"]["by_subset"]:
        if np.isfinite(record["recovered_fraction"]):
            agg[(record["subset"], record["layer"])].append(record["recovered_fraction"])
    return [{"subset": subset, "layer": layer,
             "recovered_fraction_mean_over_elements": float(np.mean(values)),
             "n_elements": len(values)}
            for (subset, layer), values in sorted(agg.items())]


def h1_cell_localization(h1):
    """How much of the symmetry error any single cell's residual stream recovers.

    Two ceilings, because they answer different questions. The per-cell mean over the seven
    elements is the one the write-up leans on: it asks whether some cell carries the frame
    dependence in general. The maximum over single (element, cell, layer) records is higher
    by construction and is reported so the averaged figure is not read as a claim that no
    cell ever matters for any one transform.
    """
    agg = defaultdict(list)
    for record in h1["localization"]["per_cell"]:
        if np.isfinite(record["recovered_fraction"]):
            agg[(record["layer"], record["position"])].append(record["recovered_fraction"])
    means = {key: float(np.mean(values)) for key, values in agg.items()}
    (best_layer, best_cell), best_mean = max(means.items(), key=lambda kv: kv[1])
    single = max(h1["localization"]["per_cell"], key=lambda r: r["recovered_fraction"])
    return {
        "max_over_cells_of_mean_over_elements": best_mean,
        "max_cell": {"layer": best_layer, "position": best_cell},
        "max_single_element_cell": {"element": single["element"], "layer": single["layer"],
                                    "position": single["position"],
                                    "recovered_fraction": single["recovered_fraction"]},
        "n_cells": len(means),
    }


def h2_decoding_of_passing_probes(h2):
    """Which causally passing probes also decode their feature better than a blind predictor.

    The pre-registered H2 bar is the intervention alone, so a probe can pass it while
    decoding no better than a majority-class or predict-the-mean baseline. That is a real
    distinction in how the finding should be read, and it is not visible from the pass count
    on its own, so the split is derived here and quoted in the write-up.
    """
    passing = [r for r in h2["records"]
               if r.get("causal", {}).get("validated") and r["causal"]["direction_as_predicted"]]
    rows = [{"feature": r["feature"], "layer": r["layer"], "metric": r["metric"],
             "test_score": r["test_score"], "baseline_score": r["baseline_score"],
             "beats_feature_blind_baseline": bool(r["test_score"] > r["baseline_score"])}
            for r in passing]
    return {
        "n_passing": len(rows),
        "n_passing_above_baseline": sum(r["beats_feature_blind_baseline"] for r in rows),
        "passing_below_baseline": [r for r in rows if not r["beats_feature_blind_baseline"]],
        "by_probe": rows,
    }


def redraw_h1_localization(h1, figures_dir):
    """Redraw the H1 per-cell heatmap from the committed record file.

    Same panels and same function scripts/08_run_interp.py uses, so a full run and this
    path produce the same figure. The colour scale spans the data rather than 0 to 1:
    nothing in this suite recovers even half the symmetry error, which is the finding, and
    a fixed full-range scale renders all seven panels as flat dark blocks that show it to
    nobody.
    """
    panels = defaultdict(list)
    for record in h1["localization"]["per_cell"]:
        panels[record["element"]].append(record)
    os.makedirs(figures_dir, exist_ok=True)
    return figures.plot_localization_heatmap(
        dict(panels), os.path.join(figures_dir, "h1_localization.png"),
        "H1: where the frame matters, per layer and cell", vmax=None)


def main():
    logs_dir = os.path.join(RESULTS_DIR, "train_logs")
    with open(os.path.join(RESULTS_DIR, "interp", "h1_equivariance.json")) as f:
        h1 = json.load(f)
    with open(os.path.join(RESULTS_DIR, "interp", "h2_probes.json")) as f:
        h2 = json.load(f)

    derived = {
        "sources": {
            "train_logs": paths.record(logs_dir, root=ROOT),
            "h1_equivariance": paths.record(os.path.join(RESULTS_DIR, "interp",
                                                         "h1_equivariance.json"), root=ROOT),
            "h2_probes": paths.record(os.path.join(RESULTS_DIR, "interp", "h2_probes.json"),
                                      root=ROOT),
        },
        "training_milestones": training_milestones(logs_dir),
        "h1_longitudinal_mean_over_elements": h1_longitudinal(h1),
        "h1_subset_localization_mean_over_elements": h1_subset_localization(h1),
        "h1_cell_localization": h1_cell_localization(h1),
        "h2_decoding_of_passing_probes": h2_decoding_of_passing_probes(h2),
    }

    out_path = os.path.join(RESULTS_DIR, "derived_aggregates.json")
    with open(out_path, "w") as f:
        json.dump(derived, f, indent=2)
    print(f"wrote {out_path}")

    figure_path = redraw_h1_localization(h1, os.path.join(RESULTS_DIR, "figures"))
    print(f"wrote {figure_path}")

    for run, entry in derived["training_milestones"].items():
        line = "  ".join(f"{k.replace('at_', '')}: {v['rolling_mean_score']:.0f}"
                         for k, v in entry.items())
        print(f"{run:<12s} {line}")
    print()
    for row in derived["h1_longitudinal_mean_over_elements"]:
        print(f"{row['env_steps']:>12,}  tie-tolerant agreement "
              f"{row.get('decision_agreement_tie_tolerant_mean_non_identity', float('nan')):.3f}")


if __name__ == "__main__":
    main()
