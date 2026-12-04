"""Aggregate the stage-2 n-tuple comparison: tables, difference intervals, figures.

Example:
  python scripts/19_report_ntuple.py

Stage 2, post-registration. Reads results/stage2/ntuple_eval.json (every agent replayed on
spawn seeds 3000..3999) and, read-only, results/agents_eval.json so the registered stage-1
numbers on seeds 0..999 can be printed beside the stage-2 ones and the seed change can be
shown not to be doing any work. Nothing under results/ outside results/stage2/ and
results/figures/stage2/ is written.

Estimators are imported from rl2048.report and rl2048.evaluate rather than reimplemented, so
a stage-2 mean, interval or reach probability is produced by exactly the code that produced
the stage-1 ones: percentile bootstrap over games with 10,000 resamples and the harness's
fixed resample seed, Wilson intervals for reach probabilities, pooling at the level of the
raw per-game arrays. Comparisons are reported as an interval on the difference, two-sample
percentile bootstrap with the same resample count and seed.
"""

import argparse
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from rl2048 import paths
from rl2048 import report
from rl2048.evaluate import _wilson_ci

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
STAGE2_DIR = os.path.join(RESULTS_DIR, "stage2")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures", "stage2")

# Tiles worth a probability of their own in the stage-2 table. 1024 and 2048 are the
# registered pair; a competent n-tuple reaches past both often enough that stopping there
# would hide most of the difference.
REACH_TILES = (1024, 2048, 4096, 8192, 16384)

FAMILY_COLOR = {"ntuple": "tab:green", "transformer": "tab:orange",
                "ppo": "tab:blue", "baseline": "tab:gray"}


def per_game(entry):
    return np.asarray(entry["metrics"]["scores"], dtype=np.float64)


def group_by_algo(entries):
    """Entries grouped by algorithm, each sorted by training seed."""
    groups = {}
    for name, entry in entries.items():
        groups.setdefault(entry["algo"], []).append((name, entry))
    return {algo: sorted(rows, key=lambda r: (r[1]["seed"] is None, r[1]["seed"]))
            for algo, rows in groups.items()}


def reach_probabilities(max_tiles):
    """P(max tile at least t) with a Wilson interval, for the tiles the table names."""
    tiles = np.asarray(max_tiles, dtype=np.int64)
    n = tiles.size
    out = {}
    for tile in REACH_TILES:
        reached = int((tiles >= tile).sum())
        lo, hi = _wilson_ci(reached, n)
        out[str(tile)] = {"p": reached / n, "ci95": [lo, hi], "games": reached}
    return out


def summarize(entries_list):
    """Pooled summary over a list of eval entries, from the raw per-game arrays."""
    scores = np.concatenate([np.asarray(e["metrics"]["scores"]) for e in entries_list])
    tiles = np.concatenate([np.asarray(e["metrics"]["max_tiles"]) for e in entries_list])
    weights = np.asarray([len(e["metrics"]["scores"]) for e in entries_list], dtype=np.float64)
    moves = np.asarray([e["metrics"]["moves_mean"] for e in entries_list], dtype=np.float64)
    summary = report.summarize_scores(
        scores, tiles, moves_mean=float((moves * weights).sum() / weights.sum()),
        n_seeds=len(entries_list) if len(entries_list) > 1 else None)
    summary["reach"] = reach_probabilities(tiles)
    return summary


def build_blocks(entries):
    """Per-seed and pooled summaries for every algorithm present, plus its pooled scores."""
    blocks = {}
    for algo, rows in group_by_algo(entries).items():
        block = {
            "family": rows[0][1]["family"],
            "runs": [name for name, _ in rows],
            "per_seed": {str(entry["seed"]): summarize([entry]) for _, entry in rows},
            "pooled": summarize([entry for _, entry in rows]),
        }
        if len(rows) >= 2:
            lo, hi = report.hierarchical_bootstrap_ci([per_game(e) for _, e in rows])
            block["hierarchical_ci95"] = [lo, hi]
        blocks[algo] = block
    return blocks


def pooled_scores(entries, algo):
    rows = group_by_algo(entries).get(algo, [])
    if not rows:
        return None
    return np.concatenate([per_game(entry) for _, entry in rows])


def contrast_pairs(entries):
    """The comparisons the write-up makes, as (label, a_scores, b_scores) triples.

    Every ranking claim in the stage-2 section is one of these, so each one gets an interval
    on the difference rather than two single-agent intervals a reader has to eyeball.
    """
    present = set(group_by_algo(entries))
    pairs = []

    def add(a, b):
        if a in present and b in present:
            pairs.append((f"{a} - {b}", pooled_scores(entries, a), pooled_scores(entries, b)))

    for reference in ("td", "ppo", "expectimax_d3", "expectimax_d2", "ntuple_4x6"):
        add("ntuple_8x6", reference)
    add("ntuple_4x6", "td")

    # The stage-1 winner specifically, not the pooled transformer: the registered write-up
    # quotes td seed 1 as its strongest run, so the n-tuple is put against that too.
    if "td_seed1" in entries and "ntuple_8x6" in present:
        pairs.append(("ntuple_8x6 - td_seed1",
                      pooled_scores(entries, "ntuple_8x6"), per_game(entries["td_seed1"])))
    return pairs


def seed_set_check(entries, stage1_path):
    """Does replaying the stage-1 checkpoints on fresh seeds move their scores?

    If the stage-2 seed set were harder or easier than the registered one, every stage-2
    comparison would inherit that. The transformer runs are the control: the same weights on
    both seed sets, with an interval on the difference.
    """
    stage1 = report.load_json(stage1_path)
    if not stage1:
        return None
    rows = {}
    for name, entry in stage1.items():
        if name not in entries:
            continue
        old = np.asarray(entry["metrics"]["scores"], dtype=np.float64)
        new = per_game(entries[name])
        row = report.difference_bootstrap_ci(new, old)
        row["stage1_mean"] = float(old.mean())
        row["stage2_mean"] = float(new.mean())
        rows[name] = row
    return rows or None


def format_table(blocks):
    header = (f"{'agent':<22}{'games':>7}{'mean':>10}{'95% CI':>20}{'median':>9}"
              f"{'IQR':>18}{'P(2048)':>9}{'P(4096)':>9}{'P(8192)':>9}{'moves':>8}")
    lines = [header, "-" * len(header)]

    def row(label, s):
        ci = f"[{s['mean_score_ci95'][0]:.0f}, {s['mean_score_ci95'][1]:.0f}]"
        iqr = f"[{s['iqr_score'][0]:.0f}, {s['iqr_score'][1]:.0f}]"
        moves = "n/a" if s["moves_mean"] is None else f"{s['moves_mean']:.0f}"
        lines.append(
            f"{label:<22}{s['n_games']:>7}{s['mean_score']:>10.1f}{ci:>20}"
            f"{s['median_score']:>9.0f}{iqr:>18}"
            f"{s['reach']['2048']['p']:>9.3f}{s['reach']['4096']['p']:>9.3f}"
            f"{s['reach']['8192']['p']:>9.3f}{moves:>8}")

    order = ["random", "greedy_merge", "expectimax_d2", "expectimax_d3", "ppo", "td",
             "ntuple_4x6", "ntuple_8x6"]
    for algo in order + [a for a in blocks if a not in order]:
        block = blocks.get(algo)
        if not block:
            continue
        if block["family"] == "baseline":
            row(algo, block["pooled"])
            continue
        for seed, summary in block["per_seed"].items():
            row(f"{algo} seed {seed}", summary)
        row(f"{algo} pooled", block["pooled"])

    hierarchical = [(algo, block["hierarchical_ci95"]) for algo, block in blocks.items()
                    if "hierarchical_ci95" in block]
    if hierarchical:
        lines.append("")
        lines.append("Seed-aware 95% CIs (resample training seeds, then games within seeds):")
        for algo, (lo, hi) in sorted(hierarchical):
            lines.append(f"  {algo:<20s} [{lo:.0f}, {hi:.0f}]")
    return "\n".join(lines)


def plot_comparison(blocks, out_path, n_games):
    """Mean score with 95 percent CI whiskers, per seed and pooled, on the stage-2 seeds."""
    order = ["random", "greedy_merge", "expectimax_d2", "expectimax_d3", "ppo", "td",
             "ntuple_4x6", "ntuple_8x6"]
    labels, means, lows, highs, colors = [], [], [], [], []
    for algo in order + [a for a in blocks if a not in order]:
        block = blocks.get(algo)
        if not block:
            continue
        family = block["family"]
        color = FAMILY_COLOR.get("ppo" if algo == "ppo" else family, "tab:purple")
        rows = ([(algo, block["pooled"])] if family == "baseline"
                else [(f"{algo} seed {s}", v) for s, v in block["per_seed"].items()]
                + [(f"{algo} pooled", block["pooled"])])
        for label, summary in rows:
            labels.append(label)
            means.append(summary["mean_score"])
            lows.append(summary["mean_score_ci95"][0])
            highs.append(summary["mean_score_ci95"][1])
            colors.append(color)

    means = np.asarray(means)
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(labels) + 2))
    positions = np.arange(len(labels))
    ax.barh(positions, means, color=colors, alpha=0.85)
    ax.errorbar(means, positions, xerr=[means - np.asarray(lows), np.asarray(highs) - means],
                fmt="none", ecolor="black", capsize=3, linewidth=1)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("mean score (95% bootstrap CI)")
    ax.set_title(f"Stage 2: n-tuple network against the stage-1 agents\n"
                 f"{n_games} games per run on spawn seeds 3000-3999, "
                 f"disjoint from the registered set", fontsize=10)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_max_tiles(blocks, out_path):
    """Max-tile distribution, pooled per algorithm."""
    order = ["expectimax_d3", "ppo", "td", "ntuple_4x6", "ntuple_8x6"]
    rows = [(algo, blocks[algo]["pooled"]) for algo in order if algo in blocks]
    if not rows:
        return None
    tiles = sorted({int(t) for _, s in rows for t in s["max_tile_histogram"]})
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.8 / len(rows)
    positions = np.arange(len(tiles))
    for i, (label, summary) in enumerate(rows):
        counts = np.asarray([summary["max_tile_histogram"].get(t, 0) for t in tiles],
                            dtype=np.float64)
        ax.bar(positions + i * width, counts / summary["n_games"], width=width, label=label)
    ax.set_xticks(positions + 0.4 - width / 2)
    ax.set_xticklabels([str(t) for t in tiles])
    ax.set_xlabel("max tile at game end")
    ax.set_ylabel("fraction of games")
    ax.set_title("Stage 2: max-tile distribution, spawn seeds 3000-3999", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def load_stage2_logs(logs_dir):
    """The n-tuple training logs, as {run: [records]}.

    results/stage2/train_logs/ is shared with other stage-2 work, so only this baseline's
    ntuple_*.jsonl files are read. The trainer appends, so a log can hold the records of an
    aborted earlier launch followed by the delivered run starting again from zero;
    report._drop_superseded is the rule stage 1 already uses for this, and it keeps, at any
    env step, the record from the segment that continued. What is left is the delivered run,
    strictly increasing in env_steps.
    """
    logs = {}
    for name in sorted(os.listdir(logs_dir)) if os.path.isdir(logs_dir) else []:
        if not name.endswith(".jsonl") or not name.startswith("ntuple_"):
            continue
        records = []
        with open(os.path.join(logs_dir, name)) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        if records:
            logs[name[:-len(".jsonl")]] = report._drop_superseded(records)
    return logs


def plot_training_curves(stage2_logs, stage1_logs, out_path):
    """Training score against env steps for the n-tuple runs and the stage-1 runs."""
    if not stage2_logs:
        return None
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, records in sorted(stage2_logs.items()):
        curve = report._curve(records)
        if curve is None:
            continue
        color = "tab:green" if "8x6" in name else "tab:olive"
        ax.plot(curve[0], curve[1], color=color, alpha=0.8, linewidth=1.2, label=name)
    for (algo, seed), records in sorted(stage1_logs.items()):
        curve = report._curve(report.drop_refilling_window(records))
        if curve is None:
            continue
        ax.plot(curve[0], curve[1], color=FAMILY_COLOR["ppo" if algo == "ppo" else "transformer"],
                alpha=0.5, linewidth=1.0, label=f"{algo} seed {seed} (stage 1)")
    ax.set_xlabel("env steps")
    ax.set_ylabel("mean score, recent completed games")
    ax.set_title("Training score at a matched budget of 50M environment steps\n"
                 "n-tuple runs against the stage-1 transformer runs", fontsize=10)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Stage-2 n-tuple comparison report.")
    parser.add_argument("--eval", default=os.path.join(STAGE2_DIR, "ntuple_eval.json"))
    parser.add_argument("--stage1-agents", default=os.path.join(RESULTS_DIR, "agents_eval.json"))
    parser.add_argument("--stage1-logs", default=os.path.join(RESULTS_DIR, "train_logs"))
    parser.add_argument("--logs", default=os.path.join(STAGE2_DIR, "train_logs"))
    parser.add_argument("--out", default=os.path.join(STAGE2_DIR, "ntuple_report.json"))
    parser.add_argument("--figures-dir", default=FIGURES_DIR)
    args = parser.parse_args()

    evaluation = report.load_json(args.eval)
    if not evaluation:
        raise SystemExit(f"{args.eval} not found; run scripts/18_eval_ntuple.py first")
    entries = evaluation["entries"]

    blocks = build_blocks(entries)
    contrasts = {label: report.difference_bootstrap_ci(a, b)
                 for label, a, b in contrast_pairs(entries)}
    control = seed_set_check(entries, args.stage1_agents)

    os.makedirs(args.figures_dir, exist_ok=True)
    stage2_logs = load_stage2_logs(args.logs)
    figures = {
        "comparison": plot_comparison(
            blocks, os.path.join(args.figures_dir, "ntuple_comparison.png"),
            evaluation["n_games"]),
        "max_tiles": plot_max_tiles(
            blocks, os.path.join(args.figures_dir, "ntuple_max_tiles.png")),
        "training_curves": plot_training_curves(
            stage2_logs, report.load_training_logs(args.stage1_logs),
            os.path.join(args.figures_dir, "ntuple_training_curves.png")),
    }

    training = {}
    for name in sorted(stage2_logs):
        summary_path = os.path.join(args.logs, f"{name}_summary.json")
        record = report.load_json(summary_path)
        last = stage2_logs[name][-1]
        training[name] = {
            "env_steps": last["env_steps"],
            "wall_seconds": last["wall_time"],
            "games": record["games"] if record else None,
            "final_training_score": last["mean_score_recent_completed_games"],
            "best_training_score": last.get("best_score"),
            "occupancy": record["occupancy"] if record else None,
            "alpha": last.get("alpha"),
        }

    out = {
        "stage": 2,
        "note": ("post-registration; every number here is measured on spawn seeds 3000..3999, "
                 "disjoint from the registered evaluation seeds 0..999, through the frozen "
                 "harness with deterministic action selection and illegal moves masked. "
                 "Intervals are 95 percent percentile bootstrap over games, 10,000 resamples, "
                 "the harness's fixed resample seed; comparisons are two-sample bootstraps on "
                 "the difference. No registered number is changed by anything here."),
        "eval_seeds": evaluation["eval_seeds"],
        "n_games_per_run": evaluation["n_games"],
        "sources": {"stage2_eval": paths.record(args.eval),
                    "stage1_agents_eval": paths.record(args.stage1_agents)},
        "blocks": blocks,
        "contrasts": contrasts,
        "seed_set_control": control,
        "training": training,
    }

    text = format_table(blocks)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    table_path = os.path.join(os.path.dirname(os.path.abspath(args.out)), "ntuple_table.txt")
    with open(table_path, "w") as f:
        f.write(text + "\n")

    print(f"Stage 2, spawn seeds {evaluation['eval_seeds'][0]}..{evaluation['eval_seeds'][1] - 1}\n")
    print(text)
    print("\nDifferences (two-sample percentile bootstrap, 10,000 resamples):")
    for label, row in contrasts.items():
        lo, hi = row["difference_ci95"]
        verdict = "excludes zero" if row["excludes_zero"] else "includes zero"
        print(f"  {label:<32s} {row['difference']:+11.1f}  [{lo:+.0f}, {hi:+.0f}]  {verdict}")
    if control:
        print("\nSeed-set control, stage-1 checkpoints on stage-2 seeds minus registered seeds:")
        for name, row in sorted(control.items()):
            lo, hi = row["difference_ci95"]
            verdict = "excludes zero" if row["excludes_zero"] else "includes zero"
            print(f"  {name:<12s} {row['stage1_mean']:>9.0f} -> {row['stage2_mean']:>9.0f}  "
                  f"{row['difference']:+9.1f}  [{lo:+.0f}, {hi:+.0f}]  {verdict}")
    print(f"\nWrote {args.out}, {table_path}, and "
          f"{len([f for f in figures.values() if f])} figures under {args.figures_dir}")


if __name__ == "__main__":
    main()
