"""Stage 2: what the causally significant heads attend to, and how their output reaches the value.

Example:
  python scripts/21_stage2_circuits.py
  python scripts/21_stage2_circuits.py --quick
  python scripts/21_stage2_circuits.py --games 1000 --workers 3

This is post-registration work and is reported separately. The frozen stage 1 comparison is
not revised, re-run or re-tuned by anything here: this script reads the winning checkpoint
and writes only under results/stage2 and results/figures/stage2. Every game it plays uses
spawn seeds from 3000 up, disjoint from the registered evaluation set (0..999) and from the
registered head-ablation set (2000..2199), so the registered measurements stay uncontaminated
and stage 2 has a measurement of its own. Uncertainty is reported the way stage 1 reports it:
a 95 percent percentile bootstrap over games or boards with 10,000 resamples, and an interval
on the difference rather than a bare point estimate whenever two conditions are compared.

Stage 1 established by ablation that seven attention heads carry essentially all of the
agent's play strength, and stopped there. The four analyses below take that one level down.

1. Attention patterns of the seven significant heads, summarized quantitatively over a
   held-out board suite against declared cell sets, and then tested causally: a head's
   pattern is replaced by its suite mean or by an unweighted pattern while its value vectors
   stay board-dependent, and the resulting policy replays the game set. That separates what a
   head routes from what it moves, which mean-ablating the whole head cannot.

2. Path patching from each significant head to the value head. The change a mean-ablation
   would make to a head's contribution is delivered to one downstream receiver at a time
   rather than to the residual stream at large, so a route can be called load-bearing or not.
   The receivers of a head are a complete cover, which is checked: delivering the delta to all
   of them at once reproduces the whole-head ablation.

3. A value lens across depth. Making every block after layer l the identity leaves the
   network's own final layer norm, mean pool and value head reading the residual stream as it
   stood at layer l. That is a full value function, so it is also a policy, and where the
   value estimate is formed can be answered in game score rather than in value units.

4. The causally idle late layers against the active early ones, including the stage 1 tension
   that layer 3 is where per-cell patching most moves the symmetry metric while layer 3
   attention is causally idle for play strength.
"""

import argparse
import glob
import json
import multiprocessing
import os
from pathlib import Path
import re
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from rl2048 import evaluate
from rl2048 import paths
from rl2048 import report
from rl2048 import symmetry
from rl2048.interp import (attention, circuits, equivariance, figures_stage2, head_ablation,
                           hooks, suites)
from rl2048.interp.stats import (bootstrap_ci_mean, bootstrap_ci_paired_diff,
                                 bootstrap_ci_ratio_of_means, ci_excludes_zero, spearman)
from rl2048.model import get_device

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
DEFAULT_RUNS_DIR = str(Path(os.environ.get("RL2048_RUNS_DIR", Path.home()/"ml-data"/"rl-2048"/"runs")))
DEFAULT_OUT_DIR = os.path.join(RESULTS_DIR, "stage2")
DEFAULT_FIGURES_DIR = os.path.join(RESULTS_DIR, "figures", "stage2")
STAGE1_ABLATION_RECORD = os.path.join(RESULTS_DIR, "interp", "h4_head_ablation.json")

# Stage 2's own game seeds. The registered evaluation runs on 0..999 and the registered head
# ablations on 2000..2199, so nothing here can touch a number the frozen comparison depends
# on. --games decides how many of the range are used and the count is reported everywhere.
STAGE2_SEED_BASE = 3000
STAGE2_SEED_LIMIT = 4000

# Boards the descriptive analyses run on, played by the declared suite policy on game seeds
# 6000 up. Held out from the stage 2 play-strength seeds as well, so the boards a pattern is
# summarized over and the games a pattern intervention is scored on are different games.
ANALYSIS_SUITE_SEED = 6000
ANALYSIS_SUITE_GAMES = 64

# Reference distribution for every mean-based intervention. This is deliberately the same
# reference stage 1 used for its head means (rl2048.interp.suites.SUITE_SEED_BASE, 512
# boards), so a stage 2 whole-head ablation is the identical intervention to a stage 1 one and
# the two differ only in which games it is scored on.
REFERENCE_SUITE_SEED = suites.SUITE_SEED_BASE
REFERENCE_BOARDS = head_ablation.DEFAULT_REFERENCE_BOARDS

# The whole-layer patch control from stage 1, reused here for the path-patching completeness
# check. Float32 accumulated through four transformer blocks does not reproduce a value bit
# for bit, and this is loose enough for that and tight enough that a real break cannot pass.
COMPLETENESS_TOLERANCE = 1e-3

QUICK_SIZES = {
    "games": 3,
    "analysis_boards": 48,
    "patch_boards": 8,
    "suite_games": 8,
    "workers": 1,
}

_CKPT_STEPS = re.compile(r"ckpt_(\d+)\.pt$")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stage 2 circuit analysis of the winning run's final checkpoint.")
    parser.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR)
    parser.add_argument("--algo", default=None,
                        help="defaults to the stage 1 winner read from the eval results")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint", default=None,
                        help="explicit checkpoint; defaults to the run's final one")
    parser.add_argument("--agents-eval", default=os.path.join(RESULTS_DIR, "agents_eval.json"))
    parser.add_argument("--stage1-ablations", default=STAGE1_ABLATION_RECORD,
                        help="the stage 1 H4 record the significant head list is read from")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--figures-dir", default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--device", default=None)
    parser.add_argument("--games", type=int, default=400,
                        help="games per behavioural condition, from seed 3000 up")
    parser.add_argument("--analysis-boards", type=int, default=1024,
                        help="boards the descriptive and value-unit analyses run on")
    parser.add_argument("--patch-boards", type=int, default=128,
                        help="boards the per-cell patching geometry runs on")
    parser.add_argument("--suite-games", type=int, default=ANALYSIS_SUITE_GAMES)
    parser.add_argument("--workers", type=int, default=3,
                        help="parallel processes playing the behavioural conditions")
    parser.add_argument("--skip-play", action="store_true",
                        help="run the board-suite analyses only, playing no games")
    parser.add_argument("--quick", action="store_true",
                        help="reduced sizes for a smoke test; never a result")
    args = parser.parse_args()
    if args.quick:
        for name, value in QUICK_SIZES.items():
            if getattr(args, name) == parser.get_default(name):
                setattr(args, name, value)
    if args.games > STAGE2_SEED_LIMIT - STAGE2_SEED_BASE:
        raise SystemExit(f"--games may not exceed {STAGE2_SEED_LIMIT - STAGE2_SEED_BASE}, the "
                         f"size of the stage 2 seed range {STAGE2_SEED_BASE}..{STAGE2_SEED_LIMIT - 1}")
    return args


def select_run(agents_eval_path, algo=None, seed=None):
    """The run stage 1 selected: the single (algorithm, seed) with the highest mean eval score.

    Read from the frozen eval results rather than decided here, and overridable by naming both
    --algo and --seed, which is what a smoke test on a named run needs.
    """
    if algo is not None and seed is not None:
        return algo, seed, "named explicitly by --algo and --seed"
    evals = report.load_agent_evals(agents_eval_path)
    if not evals:
        raise SystemExit(f"no eval results at {agents_eval_path}; stage 2 studies the run stage 1 "
                         "selected, so name it with --algo and --seed instead")
    candidates = [e for e in evals.values()
                  if (algo is None or e["algo"] == algo) and (seed is None or int(e["seed"]) == seed)]
    if not candidates:
        raise SystemExit(f"no run in {agents_eval_path} matches --algo {algo} --seed {seed}")
    best = max(candidates, key=lambda e: e["metrics"]["mean_score"])
    why = (f"stage 1 winner: highest mean eval score ({best['metrics']['mean_score']:.1f}) of "
           f"{len(candidates)} run(s) in {paths.record(agents_eval_path)}")
    return best["algo"], int(best["seed"]), why


def find_final_checkpoint(runs_dir, algo, seed):
    directory = os.path.join(runs_dir, f"{algo}_seed{seed}")
    found = sorted(glob.glob(os.path.join(directory, "ckpt_*.pt")))
    if not found:
        raise SystemExit(f"no ckpt_*.pt checkpoints under {directory}")
    return found[-1]


def significant_heads_from_stage1(path):
    """The heads whose individual ablation moved play strength, read from the stage 1 record.

    The pre-registration licenses attention-pattern narratives for exactly these heads, so the
    list is read out of the frozen result rather than written down here, and it is an error to
    proceed without it.
    """
    if not os.path.exists(path):
        raise SystemExit(f"no stage 1 head-ablation record at {path}; stage 2 takes its head "
                         "list from stage 1 rather than choosing one")
    with open(path) as f:
        record = json.load(f)
    heads = [tuple(r["heads"][0]) for r in record["records"]
             if len(r["heads"]) == 1 and r["significant"]]
    drops = {tuple(r["heads"][0]): r for r in record["records"] if len(r["heads"]) == 1}
    return sorted(heads), drops, record["unablated"]["mean_score"]


def _jsonable(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialize {type(value)!r}")


def write_json(payload, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=_jsonable)
    return path


def with_ci(values):
    mean, lo, hi = bootstrap_ci_mean(np.asarray(values, dtype=np.float64))
    return {"mean": mean, "ci95": [lo, hi]}


# ---------------------------------------------------------------------------------------
# Behavioural conditions. Each is a job dict played in a worker process by the frozen eval
# harness, so an intervened score and the unablated score differ only by the intervention.
# ---------------------------------------------------------------------------------------

_WORKER_CACHE = {}


def _worker_net(checkpoint, device):
    key = (checkpoint, device)
    if key not in _WORKER_CACHE:
        _WORKER_CACHE[key] = hooks.load_net_from_checkpoint(checkpoint, device=torch.device(device))
    return _WORKER_CACHE[key]


def _policy_for(net, job, device):
    """Build the eval policy a job describes. Every branch uses the pre-registered decision rule."""
    kind = job["kind"]
    scale, gamma = job["reward_scale"], job["gamma"]
    head_means = torch.from_numpy(np.asarray(job["head_means"])).float()
    if kind == "unablated":
        return head_ablation.make_ablated_policy(net, reward_scale=scale, gamma=gamma,
                                                 device=device)
    if kind == "heads":
        return head_ablation.make_ablated_policy(
            net, ablations=[tuple(pair) for pair in job["heads"]], head_means=head_means,
            reward_scale=scale, gamma=gamma, device=device)
    if kind == "pattern":
        means = torch.from_numpy(np.asarray(job["pattern_means"])).float()
        return attention.make_pattern_policy(
            net, [tuple(spec) for spec in job["specs"]], means=means, reward_scale=scale,
            gamma=gamma, device=device)
    if kind == "lens":
        return circuits.make_lens_policy(net, job["layer"], reward_scale=scale, gamma=gamma,
                                         device=device)
    if kind == "sublayer":
        mlp_means = torch.from_numpy(np.asarray(job["mlp_means"])).float()
        return circuits.make_sublayer_ablated_policy(
            net, attn_layers=job["attn_layers"], mlp_layers=job["mlp_layers"],
            head_means=head_means, mlp_reference=mlp_means, reward_scale=scale, gamma=gamma,
            device=device)
    if kind == "path":
        return circuits.make_path_policy(
            net, job["layer"], job["head"], head_means, job["receivers"], reward_scale=scale,
            gamma=gamma, device=device)
    raise ValueError(f"unknown job kind {kind!r}")


def play_job(job):
    """Play one behavioural condition through the frozen harness and return its metrics."""
    device = job["device"]
    if device == "cpu":
        torch.set_num_threads(1)
    net, _ = _worker_net(job["checkpoint"], device)
    policy = _policy_for(net, job, torch.device(device))
    started = time.perf_counter()
    metrics = evaluate.evaluate(policy, seeds=range(job["seeds"][0], job["seeds"][1]))
    return {
        "name": job["name"],
        "label": job["label"],
        "group": job["group"],
        "detail": job["detail"],
        "wall_seconds": time.perf_counter() - started,
        "metrics": metrics,
    }


def run_jobs(jobs, workers):
    """Play every job, in parallel when asked, and return the results in the order given."""
    if not jobs:
        return []
    if workers <= 1:
        results = []
        for index, job in enumerate(jobs):
            result = play_job(job)
            print(f"  [{index + 1}/{len(jobs)}] {result['label']}: "
                  f"mean {result['metrics']['mean_score']:.0f} "
                  f"({result['wall_seconds']:.0f}s)", flush=True)
            results.append(result)
        return results

    context = multiprocessing.get_context("spawn")
    results = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures = {pool.submit(play_job, job): index for index, job in enumerate(jobs)}
        done = 0
        for future in list(futures):
            index = futures[future]
            results[index] = future.result()
            done += 1
            print(f"  [{done}/{len(jobs)}] {results[index]['label']}: "
                  f"mean {results[index]['metrics']['mean_score']:.0f} "
                  f"({results[index]['wall_seconds']:.0f}s)", flush=True)
    return results


def paired_records(results, baseline_name):
    """Turn played conditions into paired drops against the unablated run on the same seeds."""
    by_name = {r["name"]: r for r in results}
    base = np.asarray(by_name[baseline_name]["metrics"]["scores"], dtype=np.float64)
    records = []
    for result in results:
        scores = np.asarray(result["metrics"]["scores"], dtype=np.float64)
        mean_score, mean_lo, mean_hi = bootstrap_ci_mean(scores)
        drop, drop_lo, drop_hi = bootstrap_ci_paired_diff(base, scores)
        records.append({
            "name": result["name"],
            "label": result["label"],
            "group": result["group"],
            "detail": result["detail"],
            "n_games": int(result["metrics"]["n_games"]),
            "mean_score": mean_score,
            "mean_score_ci95": [mean_lo, mean_hi],
            "unablated_mean_score": float(base.mean()),
            "score_drop": drop,
            "score_drop_ci95": [drop_lo, drop_hi],
            "significant": bool(ci_excludes_zero(drop_lo, drop_hi)),
            "p_reach_1024": result["metrics"]["p_reach_1024"],
            "p_reach_2048": result["metrics"]["p_reach_2048"],
            "moves_mean": result["metrics"]["moves_mean"],
            "scores": [int(x) for x in result["metrics"]["scores"]],
        })
    return records


# ---------------------------------------------------------------------------------------
# 1. Attention patterns
# ---------------------------------------------------------------------------------------

def run_pattern_description(net, boards, significant, device):
    """Quantitative summary of every head's attention over the analysis suite.

    Descriptive by construction. The pre-registration licenses a narrative only for the heads
    whose ablation effect excluded zero, so every summary carries the flag saying whether it
    is one of those; the rest are computed because part of the stage 2 question is how the
    idle late layers differ from the active early ones, and that comparison needs both sides.
    """
    trunk = hooks.trunk_of(net)
    error = attention.reconstruction_error(net, boards[:64], device=device)
    patterns = attention.attention_patterns(net, boards, device=device)
    licensed = {tuple(pair) for pair in significant}

    summaries = []
    for layer in range(trunk.config.n_layers):
        for head in range(trunk.config.n_heads):
            summary = attention.head_pattern_summary(patterns, boards, layer, head)
            summary["narrative_licensed"] = (layer, head) in licensed
            summaries.append(summary)

    by_layer = []
    for layer in range(trunk.config.n_layers):
        rows = [s for s in summaries if s["layer"] == layer]
        by_layer.append({
            "layer": layer,
            "mean_entropy_nats": float(np.mean([r["entropy_nats"]["mean"] for r in rows])),
            "mean_query_dependence_tv": float(np.mean([r["query_dependence_tv"]["mean"]
                                                       for r in rows])),
            "mean_board_dependence_tv": float(np.mean([r["board_dependence_tv"]["mean"]
                                                       for r in rows])),
        })

    return {
        "analysis": "attention patterns of the causally significant heads",
        "evidence": "descriptive; the causal test is the pattern-intervention play below",
        "n_boards": int(boards.shape[0]),
        "pattern_reconstruction_max_abs_error": error,
        "licensed_heads": [list(pair) for pair in significant],
        "heads": summaries,
        "by_layer": by_layer,
    }


# ---------------------------------------------------------------------------------------
# 2. Path patching
# ---------------------------------------------------------------------------------------

def run_path_patching(net, boards, head_means, significant, device, reward_scale, gamma):
    """Deliver each significant head's ablation delta to one receiver at a time.

    Two readouts per route. The value share is how much of the whole-head change in the
    afterstate value that route carries, as a ratio of means over boards with a bootstrap CI.
    The decision share is the same thing measured on the object the agent acts on: the
    fraction of boards whose greedy one-ply choice the route flips, against the fraction the
    whole-head ablation flips. The decision share is the one that predicts play strength, so
    it is what the behavioural follow-up is selected on.
    """
    trunk = hooks.trunk_of(net)
    n_layers = trunk.config.n_layers
    clean_value_fn = hooks.make_value_fn(net, device=device)
    clean_value = clean_value_fn(boards)
    clean_actions, _ = hooks.td_decision(clean_value_fn, boards, reward_scale=reward_scale,
                                         gamma=gamma)

    def measure(value_fn):
        value = value_fn(boards)
        actions, _ = hooks.td_decision(value_fn, boards, reward_scale=reward_scale, gamma=gamma)
        return value - clean_value, (actions != clean_actions).astype(np.float64)

    records, controls = [], []
    for layer, head in significant:
        whole_value, whole_flips = measure(
            circuits.make_path_value_fn(net, layer, head, head_means, ["all"], device=device))

        cover = circuits.receiver_names(n_layers, layer, splits=False)
        joint_value, _ = measure(
            circuits.make_path_value_fn(net, layer, head, head_means, cover, device=device))
        controls.append({
            "layer": int(layer),
            "head": int(head),
            "receivers": cover,
            "max_abs_difference_from_whole_head_ablation": float(
                np.abs(joint_value - whole_value).max()),
            "passed": bool(np.abs(joint_value - whole_value).max() <= COMPLETENESS_TOLERANCE),
        })

        single_sum = np.zeros_like(whole_value)
        for receiver in circuits.receiver_names(n_layers, layer, splits=True):
            value, flips = measure(circuits.make_path_value_fn(
                net, layer, head, head_means, [receiver], device=device))
            if receiver in cover:
                single_sum = single_sum + value
            value_share, value_lo, value_hi = bootstrap_ci_ratio_of_means(value, whole_value)
            flip_share, flip_lo, flip_hi = bootstrap_ci_ratio_of_means(flips, whole_flips)
            records.append({
                "layer": int(layer),
                "head": int(head),
                "receiver": receiver,
                "n_boards": int(boards.shape[0]),
                "mean_value_change": float(value.mean()),
                "value_share": value_share,
                "value_share_ci95": [value_lo, value_hi],
                "decision_flip_rate": float(flips.mean()),
                "decision_flip_share": flip_share,
                "decision_flip_share_ci95": [flip_lo, flip_hi],
                "load_bearing": bool(ci_excludes_zero(flip_lo, flip_hi) and flip_share > 0),
            })

        controls[-1].update({
            "whole_head_mean_value_change": float(whole_value.mean()),
            "whole_head_decision_flip_rate": float(whole_flips.mean()),
            "sum_of_single_path_value_changes": float(single_sum.mean()),
            "additivity_ratio": float(single_sum.mean() / whole_value.mean())
            if whole_value.mean() != 0 else float("nan"),
        })

    return {
        "analysis": "path patching from each significant head to the value head",
        "evidence": "causal; every number is an intervention on a forward pass",
        "n_boards": int(boards.shape[0]),
        "readout": "afterstate value and the greedy one-ply decision it produces",
        "completeness_control": {
            "expectation": "delivering the delta to every receiver at once reproduces the "
                           "whole-head mean-ablation, because the receivers are a complete cover",
            "tolerance": COMPLETENESS_TOLERANCE,
            "passed": bool(all(c["passed"] for c in controls)),
            "by_head": controls,
        },
        "records": records,
    }


def behavioural_paths(path_records, heads, per_head=1):
    """The routes worth replaying as games: the largest decision share per head, plus the direct one.

    Selected from the value-unit sweep rather than by hand, so which routes get the expensive
    measurement is a function of the cheap one.
    """
    chosen = []
    for layer, head in heads:
        rows = [r for r in path_records if (r["layer"], r["head"]) == (layer, head)
                and not r["receiver"].endswith(("_qk", "_v"))]
        ranked = sorted(rows, key=lambda r: r["decision_flip_share"], reverse=True)
        picks = [r["receiver"] for r in ranked[:per_head]]
        if "readout" not in picks:
            picks.append("readout")
        for receiver in picks:
            chosen.append((layer, head, receiver))
    return chosen


# ---------------------------------------------------------------------------------------
# 3. Value lens
# ---------------------------------------------------------------------------------------

def run_value_lens(net, boards, device, reward_scale, gamma):
    """Read the afterstate value out of the residual stream at every depth.

    The lens is the network's own readout, not a trained probe: blocks after the chosen layer
    are made the identity and the trunk's own final layer norm, mean pool and value head do
    the rest. A fitted ridge probe at the same depths is reported beside it, because the two
    answer different questions. The lens says the answer is already in the direction the head
    reads; the probe says it is linearly present at all.
    """
    trunk = hooks.trunk_of(net)
    table = circuits.value_lens_table(net, boards, device=device)
    final = table[-1]
    clean_value_fn = hooks.make_value_fn(net, device=device)
    clean_actions, _ = hooks.td_decision(clean_value_fn, boards, reward_scale=reward_scale,
                                         gamma=gamma)
    probe = circuits.residual_value_probe(net, boards, final, device=device)

    labels = ["embedding"] + [f"after block {i}" for i in range(trunk.config.n_layers)]
    records = []
    for depth, row in enumerate(table[:-1]):
        residual = float(((final - row) ** 2).sum())
        total = float(((final - final.mean()) ** 2).sum())
        lens_actions, _ = hooks.td_decision(
            circuits.make_lens_value_fn(net, depth - 1, device=device), boards,
            reward_scale=reward_scale, gamma=gamma)
        records.append({
            "depth": depth,
            "layer": depth - 1,
            "label": labels[depth],
            "n_boards": int(boards.shape[0]),
            "mean_lens_value": float(row.mean()),
            "mean_final_value": float(final.mean()),
            "mean_abs_error_vs_final": float(np.abs(row - final).mean()),
            "r2_vs_final": float("nan") if total == 0 else 1.0 - residual / total,
            "pearson_vs_final": float(np.corrcoef(row, final)[0, 1]),
            "spearman_vs_final": spearman(row, final),
            "decision_agreement": float((lens_actions == clean_actions).mean()),
            "fitted_probe_r2": next((p["probe_r2"] for p in probe if p["layer"] == depth - 1),
                                    float("nan")),
        })
    return {
        "analysis": "value lens across depth",
        "evidence": "descriptive in value units; the causal test is playing on the lens",
        "n_boards": int(boards.shape[0]),
        "lens": "the network's own ln_f, mean pool and value head applied to the residual "
                "stream at that depth, with every later block made the identity",
        "records": records,
        "final_row_control": {
            "expectation": "the deepest lens equals the unmodified network by construction",
            "max_abs_difference": float(np.abs(table[-2] - table[-1]).max()),
        },
    }


# ---------------------------------------------------------------------------------------
# 4. Late layers against early ones
# ---------------------------------------------------------------------------------------

def run_depth_geometry(net, boards, device):
    """What a single-cell residual patch at each depth does, and how much each sublayer writes.

    This is the measurement the stage 1 tension needs. Per-cell patching recovered most of the
    symmetry error at layer 3, and layer 3 attention is causally idle. Both can be true if a
    patch at layer 3 reaches the readout more directly than a patch at layer 0 does, which is
    a property of the architecture at this checkpoint and is measurable without any claim
    about what layer 3 computes.
    """
    donor = np.ascontiguousarray(np.roll(boards, 1, axis=0))
    records = circuits.cell_patch_propagation(net, boards, donor, device=device)
    n_layers = hooks.trunk_of(net).config.n_layers

    by_layer = []
    for layer in range(n_layers):
        rows = [r for r in records if r["layer"] == layer]
        locality = np.stack([r["locality"] for r in rows]).mean(axis=0)
        gain = np.stack([r["readout_gain"] for r in rows]).mean(axis=0)
        by_layer.append({
            "layer": layer,
            "n_boards": int(boards.shape[0]),
            "locality": with_ci(locality),
            "readout_gain": with_ci(gain),
        })

    return {
        "analysis": "how a per-cell perturbation at each depth reaches the readout",
        "evidence": "descriptive geometry of the trained network, no claim about content",
        "by_layer": by_layer,
        "sublayer_writes": circuits.sublayer_write_norms(net, boards, device=device),
    }


def run_symmetry_recovery(net, boards, device):
    """Stage 1's per-cell symmetry localization, recomputed on stage 2 boards.

    Nothing in stage 1 is rewritten by this: it is the same measurement on a held-out board
    suite, so the layer profile it produces can be set against the propagation geometry above
    without touching the frozen record.
    """
    elements = [e for e in symmetry.D4_ELEMENTS if e.name != "identity"]
    n_layers = hooks.trunk_of(net).config.n_layers
    per_cell = []
    for element in elements:
        for position in range(hooks.trunk_of(net).config.n_positions):
            result = equivariance.patch_equivariance_by_layer(
                net, boards, element, positions=[position], device=device)
            for layer in result["layers"]:
                per_cell.append({
                    "element": element.name,
                    "position": position,
                    "layer": layer["layer"],
                    "recovered_fraction": layer["recovered_fraction"],
                })

    by_layer = []
    for layer in range(n_layers):
        values = [r["recovered_fraction"] for r in per_cell
                  if r["layer"] == layer and np.isfinite(r["recovered_fraction"])]
        by_layer.append({
            "layer": layer,
            "mean_recovered_fraction": float(np.mean(values)),
            "max_recovered_fraction": float(np.max(values)),
        })
    return {
        "analysis": "per-cell symmetry-error recovery by layer, on stage 2 boards",
        "evidence": "causal patching, the stage 1 H1 localization repeated on held-out boards",
        "n_boards": int(boards.shape[0]),
        "elements": [e.name for e in elements],
        "by_layer": by_layer,
        "per_cell": per_cell,
    }


# ---------------------------------------------------------------------------------------
# Job construction and the runner
# ---------------------------------------------------------------------------------------

def build_jobs(checkpoint, device, seeds, config, means, significant, chosen_paths, n_layers,
               n_heads):
    """Every behavioural condition stage 2 measures, as picklable job dicts."""
    common = {
        "checkpoint": checkpoint,
        "device": str(device),
        "seeds": seeds,
        "reward_scale": config.get("reward_scale", 128.0),
        "gamma": config.get("gamma", 1.0),
        "head_means": means["head"],
        "mlp_means": means["mlp"],
        "pattern_means": means["pattern"],
    }
    jobs = [dict(common, kind="unablated", name="unablated", label="unablated",
                 group="baseline", detail="the unintervened network on the stage 2 seeds")]

    for layer, head in significant:
        for mode in ("mean", "uniform"):
            jobs.append(dict(
                common, kind="pattern", name=f"pattern_{mode}_L{layer}H{head}",
                label=f"L{layer}H{head} pattern {mode}", group="pattern_intervention",
                specs=[[layer, head, mode]],
                detail=f"head L{layer}H{head} forced onto its {mode} attention pattern, "
                       "value vectors still computed from the board"))

    for layer in range(-1, n_layers - 1):
        label = "embedding" if layer < 0 else f"after block {layer}"
        jobs.append(dict(common, kind="lens", name=f"lens_{layer}", layer=layer,
                         label=f"value lens, {label}", group="value_lens",
                         detail=f"blocks after layer {layer} made the identity, the network's "
                                "own readout applied at that depth"))

    for layer in range(n_layers):
        jobs.append(dict(common, kind="sublayer", name=f"ablate_attn{layer}",
                         attn_layers=[layer], mlp_layers=[],
                         label=f"attention sublayer {layer}", group="sublayer_ablation",
                         detail=f"all {n_heads} heads of layer {layer} mean-ablated"))
        jobs.append(dict(common, kind="sublayer", name=f"ablate_mlp{layer}",
                         attn_layers=[], mlp_layers=[layer],
                         label=f"MLP sublayer {layer}", group="sublayer_ablation",
                         detail=f"the MLP of layer {layer} replaced by its reference mean"))

    for layer, head, receiver in chosen_paths:
        jobs.append(dict(common, kind="path", name=f"path_L{layer}H{head}_{receiver}",
                         layer=layer, head=head, receivers=[receiver],
                         label=f"L{layer}H{head} -> {receiver}", group="path_patch",
                         detail=f"the L{layer}H{head} ablation delta delivered only to "
                                f"{receiver}"))
    return jobs


def draw_figures(patterns, paths_result, lens, geometry, played, figures_dir):
    os.makedirs(figures_dir, exist_ok=True)
    licensed_summaries = [s for s in patterns["heads"] if s["narrative_licensed"]]

    drawn = {
        "attention_patterns": figures_stage2.plot_mean_attention_patterns(
            licensed_summaries, os.path.join(figures_dir, "s2_attention_patterns.png"),
            "Stage 2: suite-mean attention of the causally significant heads"),
        "attention_key_mass": figures_stage2.plot_key_mass_boards(
            licensed_summaries, os.path.join(figures_dir, "s2_attention_key_mass.png"),
            "Stage 2: where each significant head reads on the board"),
        "path_shares": figures_stage2.plot_path_shares(
            paths_result["records"], os.path.join(figures_dir, "s2_path_patching.png"),
            "Stage 2: share of a head's whole effect carried by one route"),
        "propagation": figures_stage2.plot_propagation_by_layer(
            geometry["by_layer"], os.path.join(figures_dir, "s2_depth_geometry.png"),
            "Stage 2: how a single-cell patch at each depth reaches the readout"),
    }

    if played:
        groups = {
            "pattern_interventions": ("pattern_intervention",
                                      "Stage 2: replacing a head's attention pattern"),
            "sublayer_ablations": ("sublayer_ablation",
                                   "Stage 2: removing whole attention and MLP sublayers"),
            "path_play": ("path_patch", "Stage 2: play strength under one route at a time"),
        }
        for name, (group, title) in groups.items():
            records = [r for r in played if r["group"] == group]
            drawn[name] = figures_stage2.plot_score_drops(
                records, os.path.join(figures_dir, f"s2_{name}.png"), title)
        lens_play = [r for r in played if r["group"] == "value_lens"]
        for record in lens_play:
            record["depth"] = int(record["name"].split("_")[-1]) + 1
        lens_play = sorted(lens_play, key=lambda r: r["depth"])
        drawn["value_lens"] = figures_stage2.plot_value_lens(
            lens["records"], lens_play, os.path.join(figures_dir, "s2_value_lens.png"),
            "Stage 2: where the afterstate value is formed")

    return {name: path for name, path in drawn.items() if path}


def format_summary(summary, patterns, paths_result, lens, geometry, recovery, played):
    lines = ["", "=" * 78,
             f"Stage 2 circuits: {summary['run']['algo']} seed {summary['run']['seed']} at "
             f"{summary['run']['env_steps']:,} env steps",
             f"  checkpoint: {summary['run']['checkpoint']}",
             f"  device: {summary['run']['device']}",
             f"  game seeds: {summary['seeds'][0]}..{summary['seeds'][1]} "
             f"({summary['n_games']} games per condition), held out from the registered sets",
             "=" * 78]
    if summary["quick"]:
        lines += ["", "QUICK MODE: reduced suites and a handful of games. Not a result."]

    lines += ["", f"1. Attention patterns, {patterns['n_boards']} held-out boards "
                  f"(descriptive; reconstruction error "
                  f"{patterns['pattern_reconstruction_max_abs_error']:.2e})"]
    for head in patterns["heads"]:
        if not head["narrative_licensed"]:
            continue
        enriched = sorted((r for r in head["sets"].items() if r[1]["enriched"]),
                          key=lambda item: item[1]["enrichment"], reverse=True)[:3]
        described = ", ".join(f"{name} x{record['enrichment']:.2f}" for name, record in enriched)
        lines.append(f"  L{head['layer']}H{head['head']}  entropy "
                     f"{head['entropy_nats']['mean']:.2f} nats, board dependence "
                     f"{head['board_dependence_tv']['mean']:.3f}, top keys "
                     f"{head['top_key_cells'][:3]}; {described or 'nothing enriched'}")

    lines += ["", "2. Path patching (causal, value and decision units)",
              f"  completeness control: "
              f"{'passed' if paths_result['completeness_control']['passed'] else 'FAILED'} "
              f"(every receiver at once must reproduce the whole-head ablation)"]
    for layer, head in [(r["layer"], r["head"]) for r in paths_result["completeness_control"]["by_head"]]:
        rows = [r for r in paths_result["records"] if (r["layer"], r["head"]) == (layer, head)]
        best = max(rows, key=lambda r: r["decision_flip_share"])
        lines.append(f"  L{layer}H{head}: largest route {best['receiver']} carries "
                     f"{best['decision_flip_share']:.2f} of the decision flips "
                     f"[{best['decision_flip_share_ci95'][0]:.2f}, "
                     f"{best['decision_flip_share_ci95'][1]:.2f}]")

    lines += ["", "3. Value lens by depth (descriptive)"]
    for record in lens["records"]:
        lines.append(f"  {record['label']:<16s} R^2 vs final {record['r2_vs_final']:+.3f}, "
                     f"decision agreement {record['decision_agreement']:.3f}, "
                     f"fitted probe R^2 {record['fitted_probe_r2']:+.3f}")

    lines += ["", "4. Depth geometry (descriptive) and symmetry recovery (causal)"]
    for record in geometry["by_layer"]:
        symmetry_row = next(r for r in recovery["by_layer"] if r["layer"] == record["layer"])
        lines.append(f"  layer {record['layer']}: locality {record['locality']['mean']:.3f}, "
                     f"readout gain {record['readout_gain']['mean']:.4f}, "
                     f"mean per-cell symmetry recovery "
                     f"{symmetry_row['mean_recovered_fraction']:.3f}")

    if played:
        lines += ["", f"Behavioural conditions, {summary['n_games']} games each, paired against "
                      "the unablated run on the same seeds"]
        for record in sorted(played, key=lambda r: r["score_drop"], reverse=True):
            flag = "" if record["significant"] else "  (CI includes zero)"
            lines.append(f"  {record['label']:<34s} mean {record['mean_score']:8.0f}  drop "
                         f"{record['score_drop']:+9.0f} "
                         f"[{record['score_drop_ci95'][0]:+.0f}, "
                         f"{record['score_drop_ci95'][1]:+.0f}]{flag}")

    lines += ["", "Wrote:"] + [f"  {p}" for p in summary["written"]] + [""]
    return "\n".join(lines)


def main():
    args = parse_args()
    started = time.perf_counter()
    device = torch.device(args.device) if args.device else get_device()

    algo, seed, why = select_run(args.agents_eval, args.algo, args.seed)
    checkpoint = args.checkpoint or find_final_checkpoint(args.runs_dir, algo, seed)
    net, state = hooks.load_net_from_checkpoint(checkpoint, device=device)
    if hooks.is_policy_net(net):
        raise SystemExit("stage 2 studies the afterstate value network; the selected run is PPO")

    config = state["config"]
    reward_scale = config.get("reward_scale", 128.0)
    gamma = config.get("gamma", 1.0)
    trunk = hooks.trunk_of(net)
    n_layers, n_heads = trunk.config.n_layers, trunk.config.n_heads

    significant, stage1_drops, stage1_unablated = significant_heads_from_stage1(args.stage1_ablations)
    seeds = (STAGE2_SEED_BASE, STAGE2_SEED_BASE + args.games)

    run = {
        "algo": state["algo"],
        "seed": int(state["seed"]),
        "checkpoint": paths.record(checkpoint, base=args.runs_dir),
        "env_steps": int(state["env_steps"]),
        "selection": why,
        "device": str(device),
        "decision_readout": "greedy one-ply afterstate value (TD)",
    }
    print(f"Stage 2 on {run['algo']} seed {run['seed']} at {run['env_steps']:,} env steps, "
          f"{device}\n  {why}\n  significant heads from stage 1: "
          f"{[f'L{l}H{h}' for l, h in significant]}", flush=True)
    if args.quick:
        print("  QUICK MODE: reduced suites, not a result", flush=True)

    analysis_boards = suites.sample_board_suite(n_boards=args.analysis_boards,
                                                seed=ANALYSIS_SUITE_SEED,
                                                n_games=args.suite_games)
    patch_boards = analysis_boards[:args.patch_boards]
    reference_boards = suites.sample_board_suite(n_boards=REFERENCE_BOARDS,
                                                 seed=REFERENCE_SUITE_SEED,
                                                 n_games=args.suite_games)
    head_means = hooks.compute_head_means(net, reference_boards, device=device)
    mlp_reference = circuits.mlp_means(net, reference_boards, device=device)
    pattern_reference = attention.pattern_means(net, reference_boards, device=device)

    print("1. attention patterns ...", flush=True)
    patterns = run_pattern_description(net, analysis_boards, significant, device)
    print("2. path patching ...", flush=True)
    paths_result = run_path_patching(net, analysis_boards, head_means, significant, device,
                                     reward_scale, gamma)
    print("3. value lens ...", flush=True)
    lens = run_value_lens(net, analysis_boards, device, reward_scale, gamma)
    print("4. depth geometry ...", flush=True)
    geometry = run_depth_geometry(net, patch_boards, device)
    recovery = run_symmetry_recovery(net, patch_boards, device)

    chosen_paths = behavioural_paths(paths_result["records"],
                                     [h for h in significant if h[0] == 0])
    played = []
    if not args.skip_play:
        means = {"head": head_means.cpu().numpy(), "mlp": mlp_reference.cpu().numpy(),
                 "pattern": pattern_reference.cpu().numpy()}
        jobs = build_jobs(os.path.abspath(checkpoint), device, seeds, config, means,
                          significant, chosen_paths, n_layers, n_heads)
        print(f"Playing {len(jobs)} behavioural conditions, {args.games} games each, "
              f"{args.workers} worker(s) ...", flush=True)
        played = paired_records(run_jobs(jobs, args.workers), "unablated")

    for payload in (patterns, paths_result, lens, geometry, recovery):
        payload["run"] = run
        payload["quick"] = bool(args.quick)

    behaviour = {
        "analysis": "play strength under the stage 2 interventions",
        "evidence": "causal; the frozen evaluation harness with the intervened policy playing",
        "seeds": [seeds[0], seeds[1] - 1],
        "n_games": args.games,
        "seed_range_note": (f"stage 2 plays on spawn seeds {seeds[0]}..{seeds[1] - 1}, a subset "
                            f"of the stage 2 range {STAGE2_SEED_BASE}..{STAGE2_SEED_LIMIT - 1} "
                            "and disjoint from the registered evaluation set 0..999 and the "
                            "registered head-ablation set 2000..2199"),
        "reference_suite_note": (
            "every mean-based intervention uses the reference distribution stage 1 used: 512 "
            "boards from greedy-merge play on game seeds 3000..3063, so a stage 2 whole-head "
            "ablation is the identical intervention to a stage 1 one. Those game seeds overlap "
            "the stage 2 scoring seeds numerically and not in content: the reference boards are "
            "positions a scripted baseline reached, the scored games are positions this agent "
            "reaches, and the reference enters only as an average activation over 512 boards"),
        "stage1_reference": {
            "note": "stage 1 numbers, quoted for orientation only and not recomputed here",
            "unablated_mean_score_on_seeds_2000_2199": stage1_unablated,
            "individual_head_drops": {f"L{l}H{h}": stage1_drops[(l, h)]["score_drop"]
                                      for (l, h) in sorted(stage1_drops)},
        },
        "records": played,
        "run": run,
        "quick": bool(args.quick),
    }

    output_paths = {
        "s1_attention_patterns": os.path.join(args.out_dir, "s1_attention_patterns.json"),
        "s2_path_patching": os.path.join(args.out_dir, "s2_path_patching.json"),
        "s3_value_lens": os.path.join(args.out_dir, "s3_value_lens.json"),
        "s4_depth_geometry": os.path.join(args.out_dir, "s4_depth_geometry.json"),
        "s4_symmetry_recovery": os.path.join(args.out_dir, "s4_symmetry_recovery.json"),
        "behaviour": os.path.join(args.out_dir, "behaviour.json"),
        "summary": os.path.join(args.out_dir, "stage2_summary.json"),
    }
    for payload, key in ((patterns, "s1_attention_patterns"), (paths_result, "s2_path_patching"),
                         (lens, "s3_value_lens"), (geometry, "s4_depth_geometry"),
                         (recovery, "s4_symmetry_recovery"), (behaviour, "behaviour")):
        write_json(payload, output_paths[key])

    figure_paths = draw_figures(patterns, paths_result, lens, geometry, played,
                                args.figures_dir)

    summary = {
        "quick": bool(args.quick),
        "stage": 2,
        "post_registration": True,
        "run": run,
        "seeds": [seeds[0], seeds[1] - 1],
        "n_games": args.games,
        "sizes": {"analysis_boards": args.analysis_boards, "patch_boards": args.patch_boards,
                  "suite_games": args.suite_games, "workers": args.workers},
        "significant_heads": [list(pair) for pair in significant],
        "controls": {
            "pattern_reconstruction_max_abs_error":
                patterns["pattern_reconstruction_max_abs_error"],
            "path_completeness_passed": paths_result["completeness_control"]["passed"],
            "value_lens_final_row_max_abs_difference":
                lens["final_row_control"]["max_abs_difference"],
        },
        "wall_seconds": time.perf_counter() - started,
        "outputs": {name: paths.record(path) for name, path in output_paths.items()},
        "figures": {name: paths.record(path) for name, path in figure_paths.items()},
        "written": [paths.record(path) for path in
                    list(output_paths.values()) + list(figure_paths.values())],
    }
    write_json(summary, output_paths["summary"])
    print(format_summary(summary, patterns, paths_result, lens, geometry, recovery, played))


if __name__ == "__main__":
    main()
