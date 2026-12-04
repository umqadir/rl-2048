"""Results aggregation: load what the runs produced, build the table, draw the figures.

Nothing in this module knows any numbers. Every value it reports is computed from a file
some pipeline stage wrote: the per-game scores and max tiles the frozen eval harness saved,
and the JSONL lines the training loops appended. That is deliberate, because a results
table with a number typed into it is not a result.

Pooling across the seeds of an algorithm is done from the raw per-game scores rather than
by averaging the per-seed summaries, so a pooled mean, median, IQR and reach probability
mean exactly what the per-seed ones mean. The confidence intervals come from the eval
harness itself (the same percentile bootstrap, the same fixed resample seed, the same
Wilson interval), so a pooled CI and a per-run CI are the same estimator. Moves per game
are the one exception: the harness stores the per-run mean rather than the per-game array,
so pooled moves are the seed-count-weighted mean and there is no pooled median. Moves are a
context metric under the pre-registration, so that costs nothing.

The report is robust to a missing agents file. Before any agent has been evaluated it draws
the baselines alone, which is what makes it testable now rather than after the runs.
"""

import glob
import json
import os
import re

import numpy as np
import matplotlib

matplotlib.use("Agg")  # figures are written to disk, never shown, so no GUI backend

import matplotlib.pyplot as plt

# The CI estimators live in the eval harness. They are imported rather than reimplemented so
# that a pooled number in this table and a per-run number in a metrics file are produced by
# the same code with the same fixed seeds.
from . import paths
from .evaluate import _bootstrap_ci_mean, _wilson_ci, BOOTSTRAP_SEED, BOOTSTRAP_RESAMPLES

# Exponent thresholds behind the two reach probabilities the pre-registration names.
REACH_EXPONENTS = {"p_reach_1024": 10, "p_reach_2048": 11}

BASELINE_ORDER = ("random", "greedy_merge", "expectimax_d2", "expectimax_d3")
ALGO_ORDER = ("ppo", "td")

# Games in the trainers' rolling score window (deque maxlen in rl2048/ppo.py and
# rl2048/td.py) and the vectorized width both frozen configs run (n_envs). A resume
# rebuilds the window from empty and resets all n_envs boards at once, which the curve
# figure has to account for; see drop_refilling_window.
ROLLING_WINDOW_GAMES = 200
TRAINING_ENVS = 512

# A restarted run's first logged window holds only games that ended early, so its mean
# episode length falls to a fraction of the value the run had reached. Observed collapses
# are to 0.1-0.3 of the previous record; ordinary record-to-record movement is a few
# percent, so half is a wide margin either way.
RESTART_EPISODE_RATIO = 0.5

_LOG_NAME = re.compile(r"^(?P<algo>[a-z_]+)_seed(?P<seed>\d+)\.jsonl$")


def load_json(path):
    """Read a JSON file, or return None if it is not there yet."""
    if not path or not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _drop_superseded(records):
    """Keep, for any env step, the record from the training segment that continued.

    A killed run resumes from latest.pt, which can be up to ten minutes older than the
    last logged record, so a log may step backward in env_steps at each resume. The
    records logged after the reloaded checkpoint but before the kill describe training
    that the resumed run redid, so they are dropped: walking forward, a new record
    supersedes any earlier record at the same or a later env step. The result is
    strictly increasing in env_steps.

    The first record of each later segment is marked with resumed=True, because a resume
    also resets the trainer's rolling score window and anything reading these records has
    to know where that happened. Only resumes that show as a backward step are visible
    here: a kill that landed after the last log line of its segment leaves no trace in the
    log and is not marked.
    """
    kept = []
    for record in records:
        if kept and record["env_steps"] < kept[-1]["env_steps"]:
            record["resumed"] = True
        while kept and kept[-1]["env_steps"] >= record["env_steps"]:
            kept.pop()
        kept.append(record)
    return kept


def load_training_logs(logs_dir):
    """Every {algo}_seed{seed}.jsonl under a directory, as {(algo, seed): [records]}.

    Records superseded by a mid-training resume are dropped (see _drop_superseded), so
    every returned run is strictly increasing in env_steps. Returns an empty dict when
    the directory holds no logs, which is the state before any training has run and is
    not an error.
    """
    logs = {}
    for path in sorted(glob.glob(os.path.join(logs_dir or "", "*.jsonl"))):
        match = _LOG_NAME.match(os.path.basename(path))
        if not match:
            continue
        records = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        if records:
            logs[(match.group("algo"), int(match.group("seed")))] = _drop_superseded(records)
    return logs


def load_agent_evals(path):
    """The per-run agent eval entries written by scripts/05_eval_agents.py, or {}."""
    return load_json(path) or {}


def summarize_scores(scores, max_tiles, moves_mean=None, n_seeds=None):
    """The pre-registered metric set, computed from raw per-game arrays.

    scores and max_tiles are per-game and the same length. Everything else follows from
    them: mean with a bootstrap CI, median and IQR, the max-tile histogram, and the two
    reach probabilities with Wilson intervals.
    """
    scores = np.asarray(scores, dtype=np.float64)
    max_tiles = np.asarray(max_tiles, dtype=np.int64)
    n = int(scores.size)
    if n == 0:
        raise ValueError("cannot summarize an empty game set")

    lo, hi = _bootstrap_ci_mean(scores, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED)
    q1, q3 = np.quantile(scores, [0.25, 0.75])
    exponents = np.where(max_tiles > 0, np.log2(np.maximum(max_tiles, 1)), 0).astype(np.int64)

    summary = {
        "n_games": n,
        "mean_score": float(scores.mean()),
        "mean_score_ci95": [lo, hi],
        "median_score": float(np.median(scores)),
        "iqr_score": [float(q1), float(q3)],
        "max_tile_histogram": {int(t): int(c) for t, c in zip(*np.unique(max_tiles, return_counts=True))},
        "moves_mean": None if moves_mean is None else float(moves_mean),
    }
    if n_seeds is not None:
        summary["n_seeds"] = int(n_seeds)
    for key, threshold in REACH_EXPONENTS.items():
        reached = int((exponents >= threshold).sum())
        wl, wh = _wilson_ci(reached, n)
        summary[key] = reached / n
        summary[key + "_ci95"] = [wl, wh]
    return summary


def _summarize_entry(metrics):
    """Recompute a summary for one eval metrics dict from its own per-game arrays."""
    return summarize_scores(metrics["scores"], metrics["max_tiles"],
                            moves_mean=metrics.get("moves_mean"))


def _pool(entries):
    """Pool a list of eval metrics dicts across seeds, from the raw per-game arrays."""
    scores = np.concatenate([np.asarray(e["scores"]) for e in entries])
    max_tiles = np.concatenate([np.asarray(e["max_tiles"]) for e in entries])
    weights = np.asarray([len(e["scores"]) for e in entries], dtype=np.float64)
    means = np.asarray([e.get("moves_mean", np.nan) for e in entries], dtype=np.float64)
    moves = float((means * weights).sum() / weights.sum()) if np.isfinite(means).all() else None
    return summarize_scores(scores, max_tiles, moves_mean=moves, n_seeds=len(entries))


def hierarchical_bootstrap_ci(seed_scores, resamples=BOOTSTRAP_RESAMPLES,
                              seed=BOOTSTRAP_SEED, alpha=0.05):
    """Seed-aware percentile bootstrap CI for the pooled mean score.

    Each replicate resamples training seeds with replacement, then games within each drawn
    seed with replacement, so the interval carries cross-training-seed variation that the
    pre-registered pooled bootstrap (which treats the pooled games as one exchangeable set)
    cannot see. Declared as supplementary, non-preregistered inference in the deviations
    of docs/PROTOCOL.md (2026-07-21); the pooled game-level bootstrap stays
    the headline. With only three seeds per algorithm this interval is honest rather than
    precise, which is the point of reporting it.
    """
    arrays = [np.asarray(s, dtype=np.float64) for s in seed_scores]
    if len(arrays) < 2:
        raise ValueError("hierarchical bootstrap needs at least two seeds")
    rng = np.random.Generator(np.random.PCG64(seed))
    k = len(arrays)
    means = np.empty(resamples)
    for i in range(resamples):
        drawn = rng.integers(0, k, size=k)
        total, count = 0.0, 0
        for j in drawn:
            games = arrays[j][rng.integers(0, arrays[j].size, size=arrays[j].size)]
            total += games.sum()
            count += games.size
        means[i] = total / count
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def difference_bootstrap_ci(a_scores, b_scores, resamples=BOOTSTRAP_RESAMPLES,
                            seed=BOOTSTRAP_SEED, alpha=0.05):
    """Percentile bootstrap CI for the difference of two mean scores, a minus b.

    Each replicate resamples the two score arrays independently, which is the two-sample
    form of the estimator the eval harness already uses for a single mean. The two agents
    play the same spawn seeds, so a paired form is available, but scores across policies on
    a shared seed are essentially uncorrelated (the spawn stream diverges as soon as the
    policies choose different moves), so pairing buys nothing and the unpaired interval
    makes no assumption about the pairing.

    Reported so that a comparison between two agents carries an interval on the thing being
    compared. Two overlapping single-agent CIs are not a test of their difference, and a
    point estimate on its own says nothing about whether the ranking would survive a rerun.
    """
    a = np.asarray(a_scores, dtype=np.float64)
    b = np.asarray(b_scores, dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(seed))
    diffs = np.empty(resamples)
    for i in range(resamples):
        draw_a = a[rng.integers(0, a.size, size=a.size)].mean()
        draw_b = b[rng.integers(0, b.size, size=b.size)].mean()
        diffs[i] = draw_a - draw_b
    lo = float(np.quantile(diffs, alpha / 2))
    hi = float(np.quantile(diffs, 1 - alpha / 2))
    return {
        "difference": float(a.mean() - b.mean()),
        "difference_ci95": [lo, hi],
        "excludes_zero": bool(lo > 0 or hi < 0),
        "n_a": int(a.size),
        "n_b": int(b.size),
    }


def _algo_blocks(evals):
    """Group eval entries by algorithm into per-seed, pooled and supplementary summaries."""
    by_algo = {}
    for entry in (evals or {}).values():
        by_algo.setdefault(entry["algo"], []).append(entry)

    blocks = {}
    for algo in list(ALGO_ORDER) + [a for a in by_algo if a not in ALGO_ORDER]:
        entries = sorted(by_algo.get(algo, []), key=lambda e: e["seed"])
        if not entries:
            continue
        block = {
            "per_seed": {str(e["seed"]): _summarize_entry(e["metrics"]) for e in entries},
            "pooled": _pool([e["metrics"] for e in entries]),
            "env_steps": {str(e["seed"]): e.get("env_steps") for e in entries},
        }
        if len(entries) >= 2:
            lo, hi = hierarchical_bootstrap_ci([e["metrics"]["scores"] for e in entries])
            block["hierarchical_ci95"] = [lo, hi]
            block["hierarchical_note"] = (
                "supplementary seed-aware bootstrap (resample seeds, then games within "
                "seeds); not pre-registered, declared 2026-07-21")
        blocks[algo] = block
    return blocks


def comparison_table(baselines, agent_evals, sampled_evals=None):
    """The headline comparison, per seed and pooled, as a tidy dict.

    baselines is the results/baselines.json structure and agent_evals the
    results/agents_eval.json structure; either may be empty. Agent runs are grouped by
    algorithm, each with its per-seed summaries and a summary pooled across its seeds, which
    is the pre-registered headline comparison at matched env-step budget.

    sampled_evals is the results/ppo_sampled_eval.json structure, the supplementary
    sampled-action evaluation of the PPO runs disclosed in the pre-registration's
    deviations section. It is carried under its own key so a reader of comparison.json can
    never mistake it for a pre-registered number, and reported with the same per-seed,
    pooled and hierarchical summaries so it stands at equal prominence in the tables.
    """
    tidy = {"baselines": {}, "agents": {}, "agents_sampled": {}}

    for name in list(BASELINE_ORDER) + [n for n in (baselines or {}) if n not in BASELINE_ORDER]:
        metrics = (baselines or {}).get(name)
        if metrics:
            summary = _summarize_entry(metrics)
            summary["reduced_seed_set"] = bool(metrics.get("reduced_seed_set", False))
            tidy["baselines"][name] = summary

    tidy["agents"] = _algo_blocks(agent_evals)
    tidy["agents_sampled"] = _algo_blocks(sampled_evals)
    return tidy


def _table_rows(tidy):
    """Flatten the tidy dict into (label, summary) rows in reporting order.

    Sampled-action rows (the supplementary PPO evaluation) follow the pre-registered
    agent rows, labeled so the table itself says which protocol produced each line.
    """
    rows = [(name, summary) for name, summary in tidy["baselines"].items()]
    for algo, block in tidy["agents"].items():
        for seed, summary in block["per_seed"].items():
            rows.append((f"{algo} seed {seed}", summary))
        rows.append((f"{algo} pooled", block["pooled"]))
    for algo, block in tidy.get("agents_sampled", {}).items():
        for seed, summary in block["per_seed"].items():
            rows.append((f"{algo} sampled seed {seed}", summary))
        rows.append((f"{algo} sampled pooled", block["pooled"]))
    return rows


def format_table(tidy):
    """The comparison table as plain text, one line per agent or baseline."""
    header = (f"{'agent':<18}{'games':>7}{'mean':>10}{'95% CI':>20}{'median':>9}"
              f"{'IQR':>18}{'P(>=1024)':>11}{'P(>=2048)':>11}{'moves':>8}")
    lines = [header, "-" * len(header)]
    for label, s in _table_rows(tidy):
        ci = f"[{s['mean_score_ci95'][0]:.0f}, {s['mean_score_ci95'][1]:.0f}]"
        iqr = f"[{s['iqr_score'][0]:.0f}, {s['iqr_score'][1]:.0f}]"
        moves = "n/a" if s["moves_mean"] is None else f"{s['moves_mean']:.1f}"
        lines.append(
            f"{label:<18}{s['n_games']:>7}{s['mean_score']:>10.1f}{ci:>20}"
            f"{s['median_score']:>9.0f}{iqr:>18}{s['p_reach_1024']:>11.3f}"
            f"{s['p_reach_2048']:>11.3f}{moves:>8}"
        )
    if not tidy["agents"]:
        lines.append("")
        lines.append("No agent evaluations found: baselines only.")

    hier = [(f"{algo}{' sampled' if key == 'agents_sampled' else ''} pooled",
             block["hierarchical_ci95"])
            for key in ("agents", "agents_sampled")
            for algo, block in tidy.get(key, {}).items()
            if "hierarchical_ci95" in block]
    if hier:
        lines.append("")
        lines.append("Supplementary seed-aware 95% CIs (resample training seeds, then games;"
                     " not pre-registered):")
        for label, (lo, hi) in hier:
            lines.append(f"  {label:<20s} [{lo:.0f}, {hi:.0f}]")
    if tidy.get("agents_sampled"):
        lines.append("")
        lines.append("Rows marked 'sampled' use training-style action sampling instead of the"
                     " pre-registered argmax; see docs/PROTOCOL.md deviations.")
    return "\n".join(lines)


def _pooled_curve(runs, n_grid=200):
    """Average the per-seed learning curves onto a shared env-step grid.

    Runs log at different step counts, so a plain average would compare different points in
    training. Each seed is interpolated onto one grid spanning the steps every seed reached,
    and the average is taken there.
    """
    first_step = max(steps[0] for steps, _ in runs)
    last_step = min(steps[-1] for steps, _ in runs)
    if first_step >= last_step:
        return None, None
    grid = np.linspace(first_step, last_step, n_grid)
    curves = [np.interp(grid, steps, values) for steps, values in runs]
    return grid, np.mean(curves, axis=0)


def _curve(records, key="mean_score_recent_completed_games"):
    """One run's (env_steps, value) arrays, dropping the lines before any game finished."""
    points = [(r["env_steps"], r[key]) for r in records if r.get(key) is not None]
    if not points:
        return None
    steps, values = zip(*points)
    return np.asarray(steps, dtype=np.float64), np.asarray(values, dtype=np.float64)


def drop_refilling_window(records, n_envs=TRAINING_ENVS, collapse_ratio=RESTART_EPISODE_RATIO):
    """Drop the records logged while a restarted run's score window is still refilling.

    The training score is a mean over the last 200 completed games. A restart restores the
    weights but not the live environments: all n_envs boards are recreated empty and the
    score window starts empty. Until an env has had time to play a game to the end, the only
    games in the window are the ones that died young, so the logged mean collapses and then
    climbs back while saying nothing about the policy, whose weights are exactly the ones
    the run was killed with. Plotted as logged, that draws a sawtooth over a curve that is
    actually monotone.

    A restart is recognized two ways. Some show as a backward step in env_steps, marked by
    _drop_superseded. The rest do not, because a kill that lands after the last log line of
    its segment leaves the counter looking ordinary; those are recognized by their mechanical
    signature, a mean episode length below collapse_ratio of the previous record, which is a
    window full of truncated games rather than anything a policy does between two log lines.
    Together the two find 16 or 17 restarts in every one of the six runs, which is the
    fair-share queue's shared slice schedule showing up identically in each.

    The span dropped is n_envs * the pre-restart mean episode length: one move per env is
    one vector step, so that is how many env steps it takes before every env has finished a
    game of typical length, by which point far more than 200 games have landed. The span is
    fixed at the restart rather than waiting for a recovery, so the rule is bounded: a run
    whose games genuinely got shorter and stayed shorter is plotted again after one span and
    the regression stays visible. Everything else, including the whole first segment of
    every run, is untouched.

    This is a display rule for the training-curve figure only. It does not touch the logs,
    the milestone table, or any evaluation number, all of which read the records as logged.
    """
    kept, resume_end, previous_length = [], None, None
    for record in records:
        length = record.get("mean_episode_length")
        ending_a_span = False
        if resume_end is not None:
            if record["env_steps"] < resume_end:
                continue
            # The record that ends a span is always kept and becomes the new reference,
            # even if its games are still short. That is what bounds the rule.
            resume_end, ending_a_span = None, True
        collapsed = (length is not None and previous_length is not None
                     and length < collapse_ratio * previous_length)
        if not ending_a_span and (record.get("resumed") or collapsed) and previous_length:
            resume_end = record["env_steps"] + n_envs * float(previous_length)
            continue
        if length is not None:
            previous_length = length
        kept.append(record)
    return kept


def plot_learning_curves(logs, out_path, mask_refills=True):
    """Training score against env steps: every seed thin, each algorithm's pooled mean thick.

    Both algorithms share the axes, because the whole experiment is the comparison between
    them at a matched budget. Returns the path, or None when there is nothing to plot.

    Records logged while a resumed run's rolling score window is still refilling are dropped
    (drop_refilling_window), and the line bridges the gap. Without that the figure is a
    sawtooth: every one of the six runs was killed and resumed several times by the shared
    machine's fair-share queue, and each resume empties a 200-game window that then refills
    with the shortest, weakest games while the weights sit where the kill left them. Pass
    mask_refills=False to draw the records exactly as logged, dips included.
    """
    if not logs:
        return None
    by_algo = {}
    for (algo, seed), records in sorted(logs.items()):
        curve = _curve(drop_refilling_window(records) if mask_refills else records)
        if curve is not None:
            by_algo.setdefault(algo, []).append((seed, curve))
    if not by_algo:
        return None

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"ppo": "tab:blue", "td": "tab:orange"}
    for i, (algo, runs) in enumerate(sorted(by_algo.items())):
        color = colors.get(algo, f"C{i + 2}")
        for seed, (steps, values) in runs:
            ax.plot(steps, values, color=color, alpha=0.35, linewidth=1.0,
                    label=f"{algo} seed {seed}")
        grid, pooled = _pooled_curve([curve for _, curve in runs])
        if grid is not None:
            ax.plot(grid, pooled, color=color, linewidth=2.5, label=f"{algo} pooled")

    ax.set_xlabel("env steps")
    ax.set_ylabel("mean score, recent completed games")
    title = "Training curves"
    if mask_refills:
        title += ("\nrecords dropped while a resumed run's score window refills;"
                  " the line bridges the gap")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_max_tile_histograms(tidy, out_path):
    """Max-tile distribution for every agent and baseline, as grouped bars.

    Bars are the fraction of games ending at each max tile, so agents evaluated on different
    numbers of games stay comparable.
    """
    # Baselines and each algorithm pooled across its seeds. Per-seed histograms would
    # triple the bars for a distribution the pooled one already shows.
    rows = list(tidy["baselines"].items())
    rows += [(f"{algo} pooled", block["pooled"]) for algo, block in tidy["agents"].items()]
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
    ax.set_title("Max-tile distribution")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_agent_comparison(tidy, out_path):
    """Mean score with 95% CI whiskers for every agent and baseline, per seed and pooled."""
    rows = _table_rows(tidy)
    if not rows:
        return None
    labels = [label for label, _ in rows]
    means = np.asarray([s["mean_score"] for _, s in rows])
    lows = np.asarray([s["mean_score_ci95"][0] for _, s in rows])
    highs = np.asarray([s["mean_score_ci95"][1] for _, s in rows])

    fig, ax = plt.subplots(figsize=(9, 0.5 * len(rows) + 2))
    positions = np.arange(len(rows))
    colors = ["tab:gray" if label in tidy["baselines"]
              else "skyblue" if "sampled" in label
              else "tab:blue" if label.startswith("ppo")
              else "tab:orange" for label in labels]
    ax.barh(positions, means, color=colors, alpha=0.85)
    ax.errorbar(means, positions, xerr=[means - lows, highs - means], fmt="none",
                ecolor="black", capsize=3, linewidth=1)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("mean score (95% bootstrap CI)")
    ax.set_title("Agents and baselines, eval seeds 0..999")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def write_report(baselines_path, agents_path, logs_dir, out_dir, figures_dir=None,
                 sampled_path=None, root=None):
    """Load everything available, write results/comparison.json and the figures.

    Returns (tidy, text, figure_paths). Missing agent results, training logs or the
    supplementary sampled eval are handled by leaving those parts out, so this runs at any
    stage of the project.

    `root` is the repository root the recorded source paths are reported against; the
    caller passes its own so the record does not depend on where the package is installed.
    """
    baselines = load_json(baselines_path) or {}
    agent_evals = load_agent_evals(agents_path)
    sampled_evals = load_agent_evals(sampled_path) if sampled_path else {}
    logs = load_training_logs(logs_dir)

    figures_dir = figures_dir or os.path.join(out_dir, "figures")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    tidy = comparison_table(baselines, agent_evals, sampled_evals)
    tidy["sources"] = {
        "baselines": paths.record(baselines_path, root=root) if baselines else None,
        "agents_eval": paths.record(agents_path, root=root) if agent_evals else None,
        "ppo_sampled_eval": paths.record(sampled_path, root=root) if sampled_evals else None,
        "training_logs": sorted(f"{algo}_seed{seed}" for algo, seed in logs),
        "n_agent_runs": len(agent_evals),
    }
    text = format_table(tidy)

    with open(os.path.join(out_dir, "comparison.json"), "w") as f:
        json.dump(tidy, f, indent=2)

    figures = {
        "learning_curves": plot_learning_curves(logs, os.path.join(figures_dir, "learning_curves.png")),
        "max_tile_histograms": plot_max_tile_histograms(tidy, os.path.join(figures_dir, "max_tile_histograms.png")),
        "agent_comparison": plot_agent_comparison(tidy, os.path.join(figures_dir, "agent_comparison.png")),
    }
    return tidy, text, {k: v for k, v in figures.items() if v}
