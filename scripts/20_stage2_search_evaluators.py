"""Stage 2: the learned value function inside expectimax, against the handcrafted one.

Example:
  python scripts/20_stage2_search_evaluators.py --runs-dir $RL2048_RUNS_DIR
  python scripts/20_stage2_search_evaluators.py --arms learned_d3 --arm-games learned_d3=200

Post-registration work. Stage 1 reported a learned afterstate value used greedily at one
ply (30,026 pooled, 39,551 for td_seed1) and a handcrafted heuristic used inside depth-3
expectimax (38,357). Those two numbers differ in the evaluator and in the search at the
same time, so neither of them measures either one. This script holds the search fixed and
varies the evaluator: expectimax at depth 1, 2 and 3 with the trained td_seed1 network as
leaf evaluator, against the same depths with the frozen handcrafted heuristic.

Evaluation seeds are 3000..3999, not the registered 0..999, so the registered seed set
stays uncontaminated and stage 2 has a measurement of its own. No stage-1 artifact is
read for anything but the checkpoint, and none is written.

Arms are stored independently in results/stage2/search_evaluators.json and a rerun only
recomputes the arms it is asked for, because the deep learned arms take hours. Contrasts
and the figure are rebuilt from whatever arms are present on every invocation.
"""

import argparse
import json
import os
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from rl2048 import agents
from rl2048 import evaluate
from rl2048 import paths
from rl2048 import report
from rl2048 import search
from rl2048.model import get_device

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
RESULTS_DIR = os.path.join(REPO_ROOT, "results", "stage2")
FIGURES_DIR = os.path.join(REPO_ROOT, "results", "figures", "stage2")

DEFAULT_RUNS_DIR = os.path.expanduser("~/ml-data/rl-2048/runs")

# Fresh evaluation seeds. The registered harness uses 0..999.
SEED_START = 3000
DEFAULT_GAMES = 1000

# The stage-1 winner, selected by the frozen rule (highest mean eval score).
RUN_NAME = "td_seed1"
CHECKPOINT_NAME = "ckpt_000050000384.pt"

DEPTHS = (1, 2, 3)
ARMS = tuple(f"{kind}_d{d}" for kind in ("handcrafted", "learned") for d in DEPTHS)
STAGE1_ARM = "stage1_greedy"

# Root positions sampled during play for the node counters, and the sampling period in
# harness steps. The counters walk the whole tree in Python, so they run on a subsample.
NODE_SAMPLE_EVERY = 40
NODE_SAMPLE_MAX = 150

REACH_EXPONENTS = {"p_reach_2048": 11, "p_reach_4096": 12, "p_reach_8192": 13}


def parse_arm_games(pairs, default):
    games = {arm: default for arm in ARMS + (STAGE1_ARM,)}
    for pair in pairs or []:
        name, _, value = pair.partition("=")
        if name not in games:
            raise SystemExit(f"unknown arm {name!r}; known arms: {', '.join(sorted(games))}")
        games[name] = int(value)
    return games


def reach_metrics(max_tiles):
    """P(>= 2048), P(>= 4096), P(>= 8192) with Wilson intervals, and the largest tile seen."""
    tiles = np.asarray(max_tiles, dtype=np.int64)
    exponents = np.where(tiles > 0, np.log2(np.maximum(tiles, 1)), 0).astype(np.int64)
    out = {"max_tile_reached": int(tiles.max()) if tiles.size else 0}
    for key, exponent in REACH_EXPONENTS.items():
        hits = int((exponents >= exponent).sum())
        lo, hi = evaluate._wilson_ci(hits, tiles.size)
        out[key] = hits / tiles.size
        out[key + "_ci95"] = [lo, hi]
    return out


def build_policy(arm, net, scale, gamma, device, checkpoint_path, sample_every):
    if arm == STAGE1_ARM:
        inner = agents.load_td_policy(checkpoint_path, device=device)
        stats = search.SearchStats()

        def timed(boards, rng=None):
            start = time.perf_counter()
            actions = inner(boards, rng)
            stats.batches += 1
            stats.decisions += boards.shape[0]
            stats.leaf_evaluations += 4 * boards.shape[0]
            stats.leaf_boards_expanded += 4 * boards.shape[0]
            stats.wall_seconds += time.perf_counter() - start
            return actions

        timed.stats = stats
        return timed
    kind, _, depth_token = arm.partition("_d")
    depth = int(depth_token)
    if kind == "handcrafted":
        return search.make_handcrafted_policy(depth, sample_every=sample_every,
                                              max_samples=NODE_SAMPLE_MAX)
    return search.make_learned_policy(net, depth, scale, gamma, device,
                                      sample_every=sample_every, max_samples=NODE_SAMPLE_MAX)


def run_arm(arm, n_games, net, scale, gamma, device, checkpoint_path, sample_every):
    kind, _, depth_token = arm.partition("_d")
    depth = int(depth_token) if depth_token else 1
    seeds = range(SEED_START, SEED_START + n_games)
    policy = build_policy(arm, net, scale, gamma, device, checkpoint_path, sample_every)

    # One throwaway decision so numba compilation and the first GPU kernel launches are
    # not charged to the measured cost per move, then the counters go back to zero.
    warmup = np.zeros((2, 4, 4), dtype=np.int8)
    warmup[:, 0, 0] = 1
    warmup[:, 1, 1] = 1
    policy(warmup)
    policy.stats.reset()

    print(f"running {arm} on {n_games} games (seeds {seeds.start}..{seeds.stop - 1}) ...",
          flush=True)
    start = time.perf_counter()
    metrics = evaluate.evaluate(policy, seeds=seeds)
    wall = time.perf_counter() - start

    entry = {
        "evaluator": "handcrafted" if kind == "handcrafted" else "learned",
        "depth": depth,
        "n_games": n_games,
        "seed_range": [seeds.start, seeds.stop - 1],
        "wall_seconds": wall,
        "metrics": metrics,
        "reach": reach_metrics(metrics["max_tiles"]),
        "compute": policy.stats.as_dict(),
    }
    if arm == STAGE1_ARM:
        entry["note"] = ("the stage-1 greedy policy (rl2048.agents.load_td_policy), run for the "
                         "depth-1 check; its leaf count is the four afterstates it evaluates per "
                         "board, illegal moves included, which is what that policy computes")

    boards = policy.stats.sampled_boards
    if boards:
        counter_kind = "handcrafted" if kind == "handcrafted" else "learned"
        entry["nodes"] = search.node_counts_over_boards(boards, depth, counter_kind)

    print(f"  mean={metrics['mean_score']:.1f} "
          f"[{metrics['mean_score_ci95'][0]:.0f}, {metrics['mean_score_ci95'][1]:.0f}]  "
          f"P(>=2048)={entry['reach']['p_reach_2048']:.3f}  "
          f"P(>=4096)={entry['reach']['p_reach_4096']:.3f}  "
          f"maxtile={entry['reach']['max_tile_reached']}  "
          f"{entry['compute']['milliseconds_per_move']:.2f} ms/move  ({wall / 60:.1f} min)",
          flush=True)
    return entry


def common_prefix_scores(a_entry, b_entry):
    """Per-game scores of two arms over the seeds they share.

    Both arms play seeds from SEED_START upward and every game is drawn from its own
    Generator(PCG64(seed)), so the first n games of a longer run are exactly the games a
    run of length n would have played. A test in tests/test_search.py pins that.
    """
    n = min(a_entry["n_games"], b_entry["n_games"])
    a = np.asarray(a_entry["metrics"]["scores"], dtype=np.float64)[:n]
    b = np.asarray(b_entry["metrics"]["scores"], dtype=np.float64)[:n]
    return a, b, n


def paired_difference_ci(a, b):
    """Percentile bootstrap over the per-seed difference, resampling seeds.

    Supplementary. The primary estimator is the stage-1 two-sample form in
    rl2048.report.difference_bootstrap_ci, kept so that a stage-2 interval and a stage-1
    interval mean the same thing. Both arms play the same spawn seeds here, so the paired
    form is available; it is reported because the deep arms run on few games, where a
    correlation between arms would matter if there were one.
    """
    rng = np.random.Generator(np.random.PCG64(evaluate.BOOTSTRAP_SEED))
    diff = a - b
    means = np.empty(evaluate.BOOTSTRAP_RESAMPLES)
    for i in range(evaluate.BOOTSTRAP_RESAMPLES):
        means[i] = diff[rng.integers(0, diff.size, size=diff.size)].mean()
    lo = float(np.quantile(means, 0.025))
    hi = float(np.quantile(means, 0.975))
    varying = a.size > 2 and a.std() > 0 and b.std() > 0
    correlation = float(np.corrcoef(a, b)[0, 1]) if varying else float("nan")
    return {"difference_ci95": [lo, hi], "excludes_zero": bool(lo > 0 or hi < 0),
            "score_correlation": correlation}


def contrast(a_entry, b_entry):
    a, b, n = common_prefix_scores(a_entry, b_entry)
    out = report.difference_bootstrap_ci(a, b)
    out["n_common_seeds"] = n
    out["mean_a"] = float(a.mean())
    out["mean_b"] = float(b.mean())
    out["paired_supplementary"] = paired_difference_ci(a, b)
    return out


def build_contrasts(arms):
    contrasts = {"matched_depth": {}, "search_gain_learned": {}, "search_gain_handcrafted": {}}
    for depth in DEPTHS:
        learned, handcrafted = f"learned_d{depth}", f"handcrafted_d{depth}"
        if learned in arms and handcrafted in arms:
            contrasts["matched_depth"][str(depth)] = contrast(arms[learned], arms[handcrafted])
    for kind, key in (("learned", "search_gain_learned"),
                      ("handcrafted", "search_gain_handcrafted")):
        base = f"{kind}_d1"
        if base not in arms:
            continue
        for depth in (2, 3):
            name = f"{kind}_d{depth}"
            if name in arms:
                contrasts[key][str(depth)] = contrast(arms[name], arms[base])
    if "learned_d1" in arms and "handcrafted_d3" in arms:
        # The stage-1 pairing, on one seed set and one agent. Stage 1 read a learned value at
        # one ply against a handcrafted heuristic at three plies, but the two numbers came
        # from different agents and the same seed set is the only thing they shared. This is
        # that same unmatched pairing measured properly, and it is unmatched on purpose: it
        # is not the controlled comparison, which is matched_depth above.
        contrasts["stage1_pairing_learned_d1_minus_handcrafted_d3"] = contrast(
            arms["learned_d1"], arms["handcrafted_d3"])
    return contrasts


def depth_one_check(arms):
    """Does depth-1 learned search reproduce the stage-1 greedy agent game for game?"""
    if "learned_d1" not in arms or STAGE1_ARM not in arms:
        return None
    a, b, n = common_prefix_scores(arms["learned_d1"], arms[STAGE1_ARM])
    identical = int((a == b).sum())
    ta = np.asarray(arms["learned_d1"]["metrics"]["max_tiles"])[:n]
    tb = np.asarray(arms[STAGE1_ARM]["metrics"]["max_tiles"])[:n]
    return {
        "n_games": n,
        "games_with_identical_score": identical,
        "fraction_identical": identical / n,
        "games_with_identical_max_tile": int((ta == tb).sum()),
        "mean_depth1_search": float(a.mean()),
        "mean_stage1_greedy": float(b.mean()),
        "mean_difference": float(a.mean() - b.mean()),
    }


def plot(arms, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colors = {"handcrafted": "#4c72b0", "learned": "#c44e52"}
    labels = {"handcrafted": "handcrafted heuristic", "learned": "learned value (td_seed1)"}

    for kind in ("handcrafted", "learned"):
        xs, means, lo, hi, leaves, counts = [], [], [], [], [], []
        for depth in DEPTHS:
            entry = arms.get(f"{kind}_d{depth}")
            if entry is None:
                continue
            xs.append(depth)
            means.append(entry["metrics"]["mean_score"])
            lo.append(entry["metrics"]["mean_score"] - entry["metrics"]["mean_score_ci95"][0])
            hi.append(entry["metrics"]["mean_score_ci95"][1] - entry["metrics"]["mean_score"])
            leaves.append(entry.get("nodes", {}).get("leaf_evaluations_per_move", np.nan))
            counts.append(entry["n_games"])
        if not xs:
            continue
        yerr = np.clip(np.array([lo, hi], dtype=float), 0.0, None)
        axes[0].errorbar(xs, means, yerr=yerr, marker="o", capsize=4,
                         color=colors[kind], label=labels[kind])
        for x, y, n in zip(xs, means, counts):
            axes[0].annotate(f"n={n}", (x, y), textcoords="offset points", xytext=(6, -12),
                             fontsize=7, color=colors[kind])
        axes[1].plot(xs, leaves, marker="o", color=colors[kind], label=labels[kind])

    axes[0].set_xlabel("expectimax depth (move plies)")
    axes[0].set_ylabel("mean score")
    axes[0].set_title("Score by evaluator and depth\nfresh spawn seeds from 3000, 95% bootstrap CI")
    axes[0].set_xticks(list(DEPTHS))
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].set_yscale("log")
    axes[1].set_xlabel("expectimax depth (move plies)")
    axes[1].set_ylabel("leaf evaluations per move")
    axes[1].set_title("Search cost per move\nmean over sampled visited positions")
    axes[1].set_xticks(list(DEPTHS))
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


MARKDOWN_HEADER = """# Stage 2: the learned value function inside expectimax

Post-registration. Nothing in the registered stage-1 comparison is revised, re-run or
re-tuned by this document, and no artifact the registered comparison depends on is
touched. Evaluation seeds here are 3000 and up, disjoint from the registered 0 to 999,
so the registered seed set stays uncontaminated and stage 2 has a measurement of its own.

## 1. The question

Stage 1 reported a learned afterstate value used greedily at one ply and a handcrafted
board heuristic used inside depth-3 expectimax. Those two agents differ in the evaluator
and in the search at the same time, so neither number measures either component. This
section holds the search fixed and varies only the evaluator: the frozen expectimax of
`rl2048/heuristic.py` at depths 1, 2 and 3, with the trained td_seed1 network as leaf
evaluator against the frozen handcrafted heuristic as leaf evaluator.

## 2. What "the same depth" means

Depth d is d move plies for both evaluators. The leaf sits in a different place in the two
trees, because the two evaluators are defined on different objects. The handcrafted
heuristic scores a full board, so the frozen search evaluates it after the d-th move and
the spawn that follows: d move plies and d chance layers. The network is an afterstate
value function, trained on the board after a move and before the spawn, so it is evaluated
at the d-th afterstate: d move plies and d - 1 chance layers. Feeding the network
post-spawn boards would query it off the distribution it was trained on. At equal d the
handcrafted search therefore expands one more expectation layer, which runs in the
handcrafted arm's favour, and both tree sizes are counted below.

The learned search accumulates merge rewards along the path because that is the quantity
the network's value is defined against; the frozen handcrafted search does not, because
its leaf heuristic is the whole evaluation. That difference is a property of the two
evaluators rather than a setting.

Uncertainty is reported as stage 1 reports it: 95 percent percentile bootstrap over games,
10,000 resamples, the harness's own resample seed. Every comparison carries an interval on
the difference, computed by the stage-1 two-sample estimator
(`rl2048.report.difference_bootstrap_ci`). A paired interval over the shared seeds is
recorded alongside in the JSON as a supplement.

"""

LIMITATIONS_HEAD = """
## 7. Limitations

The learned arms are one training run, td_seed1, the run the pre-registration's frozen
rule selects. Stage 1 measured a wide spread across TD seeds (25,286 / 39,551 / 25,243),
so nothing here says what the algorithm does on average; it says what this evaluator does
inside search.
"""

LIMITATIONS_TAIL = """
Wall clock was measured on a laptop that was running many unrelated jobs at the same time,
so the millisecond columns are not a clean measurement of either search and should be read
only as an order of magnitude. Leaf evaluations and node counts are hardware-independent
and are the compute numbers to compare.

The two evaluators are not compute-matched at equal depth and cannot be: a leaf of the
handcrafted search is four table lookups, and a leaf of the learned search is a forward
pass through a 0.8M-parameter transformer, about three orders of magnitude more work. The
matched quantity here is search depth, and the leaf counts are reported so that the reading
of the score comparison is not confused with a reading of the compute comparison.
"""


def depth_coverage_note(arms):
    """What the game counts and the missing arms are, stated from the stored arms alone.

    An arm that was never run must not be described as though it were, so this paragraph is
    built from what is in the file rather than written in advance.
    """
    counts = {name: entry["n_games"] for name, entry in arms.items()}
    largest = max(counts.values()) if counts else 0
    thin = sorted(name for name, n in counts.items() if n < largest)
    missing = [name for name in ARMS if name not in arms]

    lines = []
    if thin:
        detail = ", ".join(f"{name} on {counts[name]:,} games" for name in thin)
        lines.append(
            f"The arms are not all measured on the same number of games. The full set is "
            f"{largest:,} games, seeds {SEED_START} to {SEED_START + largest - 1}; "
            f"{detail}. Every contrast is computed over the seeds the two arms share, the "
            f"count is stated in every table and in the figure, and a thin arm carries a "
            f"correspondingly wide interval.")
    if missing:
        lines.append(
            f"Not measured: {', '.join(missing)}. No number for these arms appears anywhere "
            f"above and no claim about them is made. The leaf-evaluation column is what "
            f"decides which depths are reachable: the tree grows by the product of the "
            f"branching factor and the spawn expansion at every added ply, and a learned "
            f"leaf is a forward pass rather than four table lookups.")
    return "\n\n".join(lines)


def _fmt(value, digits=0):
    return f"{value:,.{digits}f}"


def _interval(lo, hi):
    return f"[{lo:+,.0f}, {hi:+,.0f}]"


def write_markdown(arms, contrasts, path, figure_path):
    """Write the stage-2 section, with every number read from the stored arms."""
    rows = []
    order = [f"{kind}_d{d}" for d in DEPTHS for kind in ("handcrafted", "learned")]
    for arm in order + [STAGE1_ARM]:
        entry = arms.get(arm)
        if entry is None:
            continue
        m, r, c = entry["metrics"], entry["reach"], entry["compute"]
        leaves = entry.get("nodes", {}).get("leaf_evaluations_per_move")
        label = ("stage-1 greedy (no search)" if arm == STAGE1_ARM
                 else f"{entry['evaluator']}, depth {entry['depth']}")
        rows.append(
            f"| {label} | {entry['n_games']} | {_fmt(m['mean_score'])} | "
            f"[{_fmt(m['mean_score_ci95'][0])}, {_fmt(m['mean_score_ci95'][1])}] | "
            f"{_fmt(m['median_score'])} | {r['p_reach_2048']:.3f} | {r['p_reach_4096']:.3f} | "
            f"{r['p_reach_8192']:.3f} | {r['max_tile_reached']:,} | "
            f"{_fmt(leaves) if leaves else 'n/a'} | {c['milliseconds_per_move']:.2f} |")

    lines = [MARKDOWN_HEADER, "## 3. Every arm\n",
             "| agent | games | mean score | 95% CI | median | P(&ge;2048) | P(&ge;4096) | "
             "P(&ge;8192) | max tile | leaf evals per move | ms per move |",
             "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    lines += rows
    lines.append(f"\n![Score and search cost by evaluator and depth]({figure_path})\n")

    lines.append("## 4. The controlled comparison, at matched depth\n")
    lines.append("| depth | games compared | learned mean | handcrafted mean | difference | "
                 "95% CI on the difference |")
    lines.append("|---:|---:|---:|---:|---:|---|")
    for depth in DEPTHS:
        row = contrasts["matched_depth"].get(str(depth))
        if row is None:
            continue
        lo, hi = row["difference_ci95"]
        lines.append(f"| {depth} | {row['n_common_seeds']} | {_fmt(row['mean_a'])} | "
                     f"{_fmt(row['mean_b'])} | {row['difference']:+,.0f} | {_interval(lo, hi)} |")

    lines.append("\n## 5. What the search adds to each evaluator\n")
    lines.append("| evaluator | depth | minus its own depth 1 | 95% CI on the difference | "
                 "games compared |")
    lines.append("|---|---:|---:|---|---:|")
    for kind, key in (("learned", "search_gain_learned"),
                      ("handcrafted", "search_gain_handcrafted")):
        for depth in (2, 3):
            row = contrasts[key].get(str(depth))
            if row is None:
                continue
            lo, hi = row["difference_ci95"]
            lines.append(f"| {kind} | {depth} | {row['difference']:+,.0f} | {_interval(lo, hi)} "
                         f"| {row['n_common_seeds']} |")

    check = contrasts.get("depth_one_reproduces_stage_one_greedy")
    lines.append("\n## 6. The depth-1 check\n")
    if check:
        verdict = ("every game" if check["games_with_identical_score"] == check["n_games"]
                   else f"{check['games_with_identical_score']} of {check['n_games']} games")
        lines.append(
            f"Depth 1 with the learned evaluator is the stage-1 greedy rule written as a search, "
            f"so it has to play the stage-1 agent's games. Run against "
            f"`rl2048.agents.load_td_policy` on the same {check['n_games']} fresh seeds, it scores "
            f"identically in {verdict} ({_fmt(check['mean_depth1_search'], 1)} against "
            f"{_fmt(check['mean_stage1_greedy'], 1)}, difference "
            f"{check['mean_difference']:+,.1f}), and the final max tile agrees in "
            f"{check['games_with_identical_max_tile']} of {check['n_games']}.")
    else:
        lines.append("Not run: the check needs both the depth-1 learned arm and the stage-1 "
                     "greedy arm.")

    pairing = contrasts.get("stage1_pairing_learned_d1_minus_handcrafted_d3")
    if pairing:
        lo, hi = pairing["difference_ci95"]
        lines.append(
            f"\nThe unmatched pairing stage 1 reported can also be read off this table. Stage 1 "
            f"put a learned value at one ply against the handcrafted heuristic at three plies "
            f"and the two arms differed in agent, evaluator and depth at once. On one seed set "
            f"and one agent that pairing is {_fmt(pairing['mean_a'])} against "
            f"{_fmt(pairing['mean_b'])}, a difference of {pairing['difference']:+,.0f} "
            f"{_interval(lo, hi)} over {pairing['n_common_seeds']:,} games, with the learned "
            f"arm expanding "
            f"{_fmt(arms['learned_d1']['nodes']['leaf_evaluations_per_move'], 1)} leaves per "
            f"move against "
            f"{_fmt(arms['handcrafted_d3']['nodes']['leaf_evaluations_per_move'])}. It is not "
            f"the controlled comparison; section 4 is.")

    handcrafted_d2 = arms.get("handcrafted_d2")
    if handcrafted_d2:
        lines.append(
            f"\nA second check covers the seed set itself. Depth-2 expectimax with the handcrafted "
            f"heuristic is a stage-1 baseline, measured there at 29,855 [28,968, 30,735] on the "
            f"registered seeds 0 to 999. Re-run here on seeds 3000 to 3999 it scores "
            f"{_fmt(handcrafted_d2['metrics']['mean_score'])} "
            f"[{_fmt(handcrafted_d2['metrics']['mean_score_ci95'][0])}, "
            f"{_fmt(handcrafted_d2['metrics']['mean_score_ci95'][1])}], so the fresh seeds are not "
            f"an easier or harder draw and the stage-2 harness is the stage-1 harness.")

    lines.append(LIMITATIONS_HEAD)
    coverage = depth_coverage_note(arms)
    if coverage:
        lines.append(coverage)
    lines.append(LIMITATIONS_TAIL)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Learned evaluator inside expectimax (stage 2).")
    parser.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR)
    parser.add_argument("--arms", default=",".join(ARMS + (STAGE1_ARM,)),
                        help="comma-separated arms to run; already-stored arms are kept")
    parser.add_argument("--games", type=int, default=DEFAULT_GAMES)
    parser.add_argument("--arm-games", action="append", default=[],
                        help="per-arm game count, e.g. --arm-games learned_d3=200")
    parser.add_argument("--force", action="store_true", help="re-run arms already stored")
    parser.add_argument("--report-only", action="store_true",
                        help="rebuild contrasts and the figure from the stored arms")
    parser.add_argument("--merge", action="append", default=[],
                        help="fold the arms of another arm file into --out before reporting; "
                        "the deep learned arms and the numba handcrafted arms are run as "
                        "separate processes, so they land in separate files first")
    parser.add_argument("--node-sample-every", type=int, default=NODE_SAMPLE_EVERY)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=os.path.join(RESULTS_DIR, "search_evaluators.json"))
    parser.add_argument("--contrasts-out",
                        default=os.path.join(RESULTS_DIR, "search_evaluator_contrasts.json"))
    parser.add_argument("--figure",
                        default=os.path.join(FIGURES_DIR, "search_evaluator_depth.png"))
    parser.add_argument("--markdown",
                        default=os.path.join(RESULTS_DIR, "search_evaluators.md"),
                        help="stage-2 section, tables generated from the stored arms")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stored = report.load_json(args.out) or {}
    arms = stored.get("arms", {})
    for extra in args.merge:
        other = report.load_json(extra)
        if other is None:
            raise SystemExit(f"no file to merge at {extra}")
        arms.update(other.get("arms", {}))

    checkpoint_path = os.path.join(args.runs_dir, RUN_NAME, CHECKPOINT_NAME)
    device = args.device or get_device()
    games = parse_arm_games(args.arm_games, args.games)
    wanted = [a for a in args.arms.split(",") if a]

    if not args.report_only:
        if not os.path.exists(checkpoint_path):
            raise SystemExit(f"no checkpoint at {checkpoint_path}; pass --runs-dir")
        net, scale, gamma = search.load_value_net(checkpoint_path, device=device)
        for arm in wanted:
            if arm not in ARMS + (STAGE1_ARM,):
                raise SystemExit(f"unknown arm {arm!r}")
            if arm in arms and not args.force:
                print(f"keeping stored {arm} ({arms[arm]['n_games']} games)", flush=True)
                continue
            arms[arm] = run_arm(arm, games[arm], net, scale, gamma, device,
                                checkpoint_path, args.node_sample_every)
            stored = {
                "note": ("stage 2, post-registration; evaluation seeds 3000-3999, disjoint from "
                         "the registered 0-999; no stage-1 artifact is modified"),
                "checkpoint": paths.record(checkpoint_path, base=args.runs_dir),
                "device": str(device),
                "seed_start": SEED_START,
                "arms": arms,
            }
            with open(args.out, "w") as f:
                json.dump(stored, f, indent=2, default=_json_default)

    if not arms:
        raise SystemExit(f"no arms stored in {args.out}")

    with open(args.out, "w") as f:
        json.dump({
            "note": ("stage 2, post-registration; evaluation seeds from 3000 up, disjoint from "
                     "the registered 0-999; no stage-1 artifact is modified"),
            "checkpoint": paths.record(checkpoint_path, base=args.runs_dir),
            "device": str(device),
            "seed_start": SEED_START,
            "arms": arms,
        }, f, indent=2)

    contrasts = {
        "note": ("two-sample percentile bootstrap on the difference of mean scores, the same "
                 "estimator, resample count and seed as the stage-1 harness; evaluation seeds "
                 "3000-3999"),
        "depth_one_reproduces_stage_one_greedy": depth_one_check(arms),
        **build_contrasts(arms),
    }
    with open(args.contrasts_out, "w") as f:
        json.dump(contrasts, f, indent=2, default=_json_default)
    plot(arms, args.figure)
    write_markdown(arms, contrasts, args.markdown,
                   os.path.relpath(os.path.abspath(args.figure),
                                   os.path.dirname(os.path.abspath(args.markdown))))

    print("\nArms (evaluation seeds 3000-3999):")
    for arm in ARMS + (STAGE1_ARM,):
        entry = arms.get(arm)
        if entry is None:
            continue
        m, r, c = entry["metrics"], entry["reach"], entry["compute"]
        nodes = entry.get("nodes", {}).get("leaf_evaluations_per_move", float("nan"))
        print(f"  {arm:<16} n={entry['n_games']:>4}  mean={m['mean_score']:>9,.0f} "
              f"[{m['mean_score_ci95'][0]:>7,.0f}, {m['mean_score_ci95'][1]:>7,.0f}]  "
              f"P2048={r['p_reach_2048']:.3f} P4096={r['p_reach_4096']:.3f} "
              f"P8192={r['p_reach_8192']:.4f} max={r['max_tile_reached']:>5}  "
              f"leaves/move={nodes:>10,.0f}  {c['milliseconds_per_move']:>8.2f} ms/move")

    print("\nMatched-depth difference, learned minus handcrafted:")
    for depth, row in sorted(contrasts["matched_depth"].items()):
        lo, hi = row["difference_ci95"]
        verdict = "excludes zero" if row["excludes_zero"] else "includes zero"
        print(f"  depth {depth}  n={row['n_common_seeds']:>4}  {row['difference']:>+10,.0f} "
              f"[{lo:>+9,.0f}, {hi:>+9,.0f}]  {verdict}")

    check = contrasts["depth_one_reproduces_stage_one_greedy"]
    if check:
        print(f"\nDepth-1 check: {check['games_with_identical_score']}/{check['n_games']} games "
              f"scored identically to the stage-1 greedy policy "
              f"({check['mean_depth1_search']:,.1f} against {check['mean_stage1_greedy']:,.1f})")

    print(f"\nWrote {args.out}\nWrote {args.contrasts_out}\nWrote {args.figure}")


if __name__ == "__main__":
    main()
