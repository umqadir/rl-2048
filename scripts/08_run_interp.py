"""Run the pre-registered interpretability analyses (H1-H4) on the winning trained run.

Example:
  python scripts/08_run_interp.py
  python scripts/08_run_interp.py --algo td --seed 1
  python scripts/08_run_interp.py --quick

Selects the run the pre-registration says to study (the single algorithm and seed with the
highest mean eval score in results/agents_eval.json), then runs the four declared analyses
on its checkpoints and writes one JSON per hypothesis under results/interp, a combined
summary, and the figures under results/figures. Nothing here trains and nothing here
produces a headline eval number: it reads checkpoints and intervenes on them.

Every number written is computed here from the checkpoint. The reduced --quick mode exists
to smoke-test the plumbing against a random net and is not a result: it shrinks every suite
and plays a handful of games, and it stamps "quick": true on everything it writes so a
smoke-test file can never be mistaken for the real thing.

Both algorithms are supported throughout, because which one wins is not knowable here. The
decision-relevant readout follows the winner: the masked action logits for PPO, and the
greedy one-ply afterstate value for TD. The adapters in rl2048.interp.hooks pick the right
one from the net, so no analysis below branches on the algorithm.
"""

import argparse
import glob
import json
import os
import re
import time

import numpy as np

from rl2048 import env
from rl2048 import paths
from rl2048 import report
from rl2048 import symmetry
from rl2048.interp import (equivariance, figures, head_ablation, hooks, matched_pairs,
                           probes, suites)
from rl2048.model import get_device

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
DEFAULT_RUNS_DIR = os.path.expanduser("~/ml-data/rl-2048/runs")
DEFAULT_OUT_DIR = os.path.join(RESULTS_DIR, "interp")
DEFAULT_FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

# Board-suite seeds. A suite plays one game per seed from its base, so these offsets keep
# H1's boards, H2's boards and H3's base positions on disjoint games: H1 runs from 3000,
# H3's base suite from 3500 (matched_pairs adds its own PAIR_SEED_OFFSET of 500 before
# playing, over a fixed 32 games), and H2 from 4000. H1 therefore has 500 games of room and
# H2 has no ceiling, so the three stay disjoint for any --suite-games this would sanely be
# given.
#
# Passing the held-out base to H3 is the point of H3_PAIR_SEED rather than a formality:
# matched_pairs defaults to seed 0, which would put its base games on spawn seeds 500..531,
# inside the frozen 0..999 eval range that suites.py exists to stay out of.
H1_SUITE_SEED = suites.SUITE_SEED_BASE
H2_SUITE_SEED = suites.SUITE_SEED_BASE + 1000
H3_PAIR_SEED = suites.SUITE_SEED_BASE

# The three orbits of the sixteen cells under D4, which is the position-subset granularity
# H1 localizes at. The choice is forced by the group rather than picked to look tidy: every
# D4 element permutes the cells, corners can only map to corners, edge cells only to edge
# cells and the centre only to itself, so these are the coarsest subsets that a board
# transform cannot mix. Any frame dependence has to live inside them.
POSITION_SUBSETS = {
    "corners": (0, 3, 12, 15),
    "edges": (1, 2, 4, 7, 8, 11, 13, 14),
    "center": (5, 6, 9, 10),
}

# Tolerances for the whole-layer patch control. The recovery tolerance is loose enough for
# float32 accumulated through four transformer layers and tight enough that a real break in
# the patching path cannot slip through.
CONTROL_RECOVERY_TOLERANCE = 1e-3

# Flatness allows an absolute floor, which is the tolerance the equivariance tests hold the
# architectural claim to on a near-zero-error random net, or a small fraction of the metric's
# own scale, whichever is larger. The relative term matters because a trained network's
# equivariance error is orders of magnitude above a random one's, and the only thing
# separating the layers is float32 accumulated through the trunk, which grows with it. A
# spread of a thousandth of the baseline error is still flat by any reading: a patching path
# that actually differed by layer would differ on the order of the baseline itself.
CONTROL_FLATNESS_TOLERANCE = 1e-4
CONTROL_FLATNESS_RELATIVE = 1e-3

# The pre-registered play-strength set for H4: 200 games on seeds 2000..2199, disjoint from
# the 0..999 eval set.
ABLATION_SEED_BASE = 2000
PREREGISTERED_ABLATION_GAMES = 200

# Sizes for --quick. Small enough to run the whole pipeline in seconds on a random net,
# which is all this mode is for.
QUICK_SIZES = {
    "suite_size": 24,
    "suite_games": 8,
    "patch_boards": 8,
    "probe_boards": 48,
    "pairs": 4,
    "ablation_games": 3,
    "top_k": 2,
}

_RUN_NAME = re.compile(r"^(?P<algo>ppo|td)_seed(?P<seed>\d+)$")
_CKPT_STEPS = re.compile(r"ckpt_(\d+)\.pt$")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the pre-registered interpretability analyses on a trained run.")
    parser.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR)
    parser.add_argument("--algo", choices=("ppo", "td"), default=None,
                        help="defaults to the pre-registered winner from the eval results")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint", default=None,
                        help="explicit checkpoint; defaults to the run's final one")
    parser.add_argument("--agents-eval", default=os.path.join(RESULTS_DIR, "agents_eval.json"))
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--figures-dir", default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--device", default=None, help="torch device, defaults to MPS when available")
    parser.add_argument("--quick", action="store_true",
                        help="reduced sizes for a smoke test; never a result")
    parser.add_argument("--suite-size", type=int, default=512,
                        help="boards in the H1 equivariance suite")
    parser.add_argument("--suite-games", type=int, default=64,
                        help="games played to build a board suite")
    parser.add_argument("--patch-boards", type=int, default=128,
                        help="boards used for the H1 residual-stream patching")
    parser.add_argument("--probe-boards", type=int, default=1024,
                        help="boards the H2 probes are trained and tested on")
    parser.add_argument("--pairs", type=int, default=128, help="pairs per H3 suite")
    parser.add_argument("--ablation-games", type=int, default=PREREGISTERED_ABLATION_GAMES,
                        help="games per H4 ablation, from seed 2000 up; pre-registered as 200")
    parser.add_argument("--top-k", type=int, default=3,
                        help="individually significant heads to ablate together in H4")
    parser.add_argument("--alpha-scale", type=float, default=1.0,
                        help="H2 intervention size, in mean residual norms")
    args = parser.parse_args()
    if args.quick:
        # --quick shrinks every size the caller did not name, so an explicit --pairs still
        # wins over it rather than being dropped without a word. A size is treated as named
        # when it differs from its default, which reads an explicitly passed default as no
        # request at all; that costs nothing, since it asks for what it would have got.
        for name, value in QUICK_SIZES.items():
            if getattr(args, name) == parser.get_default(name):
                setattr(args, name, value)
    return args


def select_run(agents_eval_path, algo=None, seed=None):
    """The run the interp phase studies, chosen by the pre-registered rule.

    The rule is the single (algorithm, seed) with the highest mean eval score, so it is read
    off the frozen eval results rather than decided here. Naming both --algo and --seed
    overrides the rule, which is what a smoke test and any follow-up on a named run need.
    With neither the eval file nor an explicit run this stops and says so, because guessing
    which run won is exactly the thing the pre-registration exists to prevent.
    """
    if algo is not None and seed is not None:
        return algo, seed, "named explicitly by --algo and --seed"

    evals = report.load_agent_evals(agents_eval_path)
    if not evals:
        raise SystemExit(
            f"no eval results at {agents_eval_path}, so the pre-registered winner cannot be "
            "selected. Run scripts/05_eval_agents.py first, or name the run with --algo and "
            "--seed.")

    candidates = [e for e in evals.values()
                  if (algo is None or e["algo"] == algo)
                  and (seed is None or int(e["seed"]) == seed)]
    if not candidates:
        raise SystemExit(f"no run in {agents_eval_path} matches --algo {algo} --seed {seed}")

    best = max(candidates, key=lambda e: e["metrics"]["mean_score"])
    why = (f"highest mean eval score ({best['metrics']['mean_score']:.1f}) of "
           f"{len(candidates)} run(s) in {paths.record(agents_eval_path, root=ROOT)}")
    return best["algo"], int(best["seed"]), why


def find_checkpoints(runs_dir, algo, seed):
    """Every saved checkpoint of a run, oldest first.

    Names are zero-padded by env step, so sorting them orders them by training progress.
    latest.pt is skipped: it is a copy of one of these, and counting it twice would put a
    duplicate point on the longitudinal plot.
    """
    directory = os.path.join(runs_dir, f"{algo}_seed{seed}")
    paths = sorted(glob.glob(os.path.join(directory, "ckpt_*.pt")))
    if not paths:
        raise SystemExit(f"no ckpt_*.pt checkpoints under {directory}")
    return paths


def env_steps_of(path):
    """The env-step count a checkpoint filename encodes."""
    return int(_CKPT_STEPS.search(os.path.basename(path)).group(1))


def _jsonable(value):
    """Fallback for the odd numpy scalar an analysis hands back inside a record."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialize {type(value)!r}")


def write_json(payload, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=_jsonable)
    return path


def check_whole_layer_control(control, is_policy):
    """Check the pre-registered whole-layer control rather than assuming it.

    A whole-layer patch cuts the computational graph, so the run on g s recomputes the s
    run's own output. What that does to the H1 metric depends on which metric the winner
    has, and the difference is worth stating because only one of the two lands on the
    round number the pre-registration names.

    On the TD side the metric is |V(g s) - V(s)|, the patch drives it to zero, and the
    recovered fraction is exactly 1.0 at every layer.

    On the PPO side the metric is KL(policy(g s) || g policy(s)). The patched run produces
    policy(s), not g policy(s), because the head reads a mean-pooled residual and a mean
    pool cannot tell the network which way up the board was. So the patch removes the run's
    dependence on the board's orientation and leaves behind exactly the error an
    orientation-blind policy would have, which is generically nonzero.

    Either way the number is architecturally forced and identical at every layer, and that
    flatness is the property that makes this a control instead of a localization. So
    flatness is what is checked for both, and the recovery to 1.0 is checked in addition
    wherever the metric admits it.
    """
    checks = []
    for record in control:
        errors = [layer["error_after_patch"] for layer in record["layers"]]
        recovered = [layer["recovered_fraction"] for layer in record["layers"]]
        spread = float(max(errors) - min(errors))
        tolerance = max(CONTROL_FLATNESS_TOLERANCE,
                        CONTROL_FLATNESS_RELATIVE * abs(record["baseline_error"]))
        entry = {
            "element": record["element"],
            "baseline_error": record["baseline_error"],
            "error_after_patch_by_layer": errors,
            "recovered_fraction_by_layer": recovered,
            "flat_across_layers": bool(spread <= tolerance),
            "flatness_spread": spread,
            "flatness_tolerance": tolerance,
        }
        if not is_policy:
            entry["recovers_one"] = bool(
                max(abs(r - 1.0) for r in recovered) <= CONTROL_RECOVERY_TOLERANCE)
        checks.append(entry)

    passed = all(c["flat_across_layers"] for c in checks) and (
        is_policy or all(c["recovers_one"] for c in checks))
    return {
        "passed": bool(passed),
        "expectation": (
            "flat across layers; the recovered fraction is the orientation-blind floor "
            "rather than 1.0, because the policy KL compares against g policy(s) while the "
            "patched run produces policy(s)"
            if is_policy else
            "flat across layers and a recovered fraction of exactly 1.0 at every layer"),
        "is_localization": False,
        "flatness_tolerance_floor": CONTROL_FLATNESS_TOLERANCE,
        "flatness_tolerance_relative": CONTROL_FLATNESS_RELATIVE,
        "recovery_tolerance": None if is_policy else CONTROL_RECOVERY_TOLERANCE,
        "by_element": checks,
    }


def run_h1(net, state, checkpoint_paths, final_path, suite, patch_boards, device, runs_dir):
    """H1: is the learned computation D4-equivariant, and where does the frame matter?

    Two parts, both pre-registered. The metric runs over all eight group elements and over
    every saved checkpoint, so the write-up can say whether equivariance emerged during
    training rather than only whether it is there at the end. The causal follow-up then
    patches the s run's residual stream into the g s run to localize the frame dependence,
    at whole-layer granularity (the control), per cell, and over the three D4 orbits of the
    cells (the position subsets).

    The identity element is measured but not patched: its error is zero by construction, so
    there is nothing to localize and a recovered fraction would be a division by zero
    dressed up as a result.
    """
    config = state["config"]
    longitudinal = equivariance.equivariance_across_checkpoints(
        checkpoint_paths, suite, device=device, runs_dir=runs_dir)
    final_recorded = paths.record(final_path, base=runs_dir)
    final = [r for r in longitudinal if r["checkpoint"] == final_recorded]
    if not final:
        final = equivariance.net_equivariance(
            net, suite, device=device, reward_scale=config.get("reward_scale"),
            gamma=config.get("gamma"))

    is_policy = hooks.is_policy_net(net)
    elements = [e for e in symmetry.D4_ELEMENTS if e.name != "identity"]

    control, per_cell, subsets = [], [], []
    for element in elements:
        control.append(equivariance.patch_equivariance_by_layer(
            net, patch_boards, element, positions=None, device=device))
        for position in range(net.trunk.config.n_positions):
            result = equivariance.patch_equivariance_by_layer(
                net, patch_boards, element, positions=[position], device=device)
            for layer in result["layers"]:
                per_cell.append({
                    "element": element.name,
                    "position": position,
                    "layer": layer["layer"],
                    "recovered_fraction": layer["recovered_fraction"],
                    "error_after_patch": layer["error_after_patch"],
                    "baseline_error": result["baseline_error"],
                })
        for name, cells in POSITION_SUBSETS.items():
            result = equivariance.patch_equivariance_by_layer(
                net, patch_boards, element, positions=list(cells), device=device)
            for layer in result["layers"]:
                subsets.append({
                    "element": element.name,
                    "subset": name,
                    "positions": list(cells),
                    "layer": layer["layer"],
                    "recovered_fraction": layer["recovered_fraction"],
                    "error_after_patch": layer["error_after_patch"],
                    "baseline_error": result["baseline_error"],
                })

    return {
        "hypothesis": "H1 symmetry equivariance",
        "metric": "kl" if is_policy else "value_invariance_and_decision_agreement",
        "n_boards": int(suite.shape[0]),
        "final_checkpoint": final,
        "longitudinal": longitudinal,
        "checkpoints": [{"path": paths.record(p, base=runs_dir), "env_steps": env_steps_of(p)}
                        for p in checkpoint_paths],
        "localization": {
            "n_boards": int(patch_boards.shape[0]),
            "elements": [e.name for e in elements],
            "position_subsets": {k: list(v) for k, v in POSITION_SUBSETS.items()},
            "whole_layer_control": control,
            "control_check": check_whole_layer_control(control, is_policy),
            "per_cell": per_cell,
            "by_subset": subsets,
        },
    }


def run_h2(net, boards, device, alpha_scale, seed):
    """H2: linear probes for the declared features, and the interventions that validate them.

    Every declared feature at every layer, trained on part of a held-out suite and scored on
    the rest, then pushed along the probe direction to see whether the decision follows. A
    probe counts only if the effect's bootstrap CI excludes zero and points the way the
    declared hypothesis said it would. The ones that fail come back in negative_results,
    which is where a feature that decodes cleanly and steers nothing has to be reported.
    """
    records = probes.run_probes(net, boards, device=device, seed=seed, alpha_scale=alpha_scale)
    validated = [r for r in records if figures.probe_passed(r)]
    return {
        "hypothesis": "H2 causally validated feature probes",
        "n_boards": int(boards.shape[0]),
        "alpha_scale": float(alpha_scale),
        "features": [spec.name for spec in probes.PROBE_SPECS],
        "records": records,
        "validated": [{"feature": r["feature"], "layer": r["layer"],
                       "test_score": r["test_score"], "effect": r["causal"]["effect"],
                       "effect_ci95": r["causal"]["effect_ci95"],
                       "readout": r["causal"]["readout"]}
                      for r in validated],
        "negative_results": [{"feature": r["feature"], "layer": r["layer"],
                              "test_score": r["test_score"],
                              "baseline_score": r["baseline_score"],
                              "effect": r["causal"]["effect"],
                              "effect_ci95": r["causal"]["effect_ci95"],
                              "validated": r["causal"]["validated"],
                              "direction_as_predicted": r["causal"]["direction_as_predicted"],
                              "hypothesis": r["causal"]["hypothesis"]}
                             for r in probes.negative_results(records)],
        "n_validated": len(validated),
        "n_probes": len(records),
    }


def run_h3(net, n_pairs, device):
    """H3: constructed pairs differing in one feature, and where that difference bites.

    The primary suites are merge availability on an axis, which is the strongest
    single-feature control the game permits: a pair that flips a vertical merge flips it for
    up and for down together, so the feature is the axis and the direction only names the
    readout. A policy net has four separate decisions to watch, so all four are run; a value
    net has one readout and the two directions of an axis would return the same number
    twice, so one per axis is run instead. The secondary suite is the max tile in a corner
    or off it.

    The whole-layer patch is a free correctness control here, and unlike the H1 one it must
    land on exactly 1.0 for either algorithm: the readout is a raw logit contrast or a raw
    value, so transplanting the whole layer transplants the entire clean-to-corrupted gap.
    """
    directions = ((env.UP, env.DOWN, env.LEFT, env.RIGHT) if hooks.is_policy_net(net)
                  else (env.UP, env.LEFT))
    n_base = max(256, 8 * n_pairs)

    results = []
    for direction in directions:
        suite = matched_pairs.merge_pairs(n_pairs, direction, seed=H3_PAIR_SEED, n_base=n_base)
        result = matched_pairs.localize(net, suite, device=device)
        result["role"] = "primary"
        result["axis"] = matched_pairs.AXIS_NAMES[direction]
        result["readout_direction"] = matched_pairs.DIRECTION_NAMES[direction]
        results.append(result)

    corner = matched_pairs.corner_pairs(n_pairs, seed=H3_PAIR_SEED, n_base=n_base)
    result = matched_pairs.localize(net, corner, device=device)
    result["role"] = "secondary"
    result["axis"] = None
    result["readout_direction"] = None
    results.append(result)

    control = []
    for result in results:
        recovered = [layer["recovered_fraction"] for layer in result["by_layer"]]
        control.append({
            "suite": result["suite"],
            "recovered_fraction_by_layer": recovered,
            "recovers_one": bool(recovered and max(abs(r - 1.0) for r in recovered)
                                 <= CONTROL_RECOVERY_TOLERANCE),
        })

    return {
        "hypothesis": "H3 matched-pair localization",
        "n_pairs": int(n_pairs),
        "pair_seed": H3_PAIR_SEED,
        "suites": results,
        "whole_layer_control": {
            "passed": bool(all(c["recovers_one"] for c in control)),
            "expectation": "exactly 1.0 at every layer, by construction of the readout",
            "is_localization": False,
            "tolerance": CONTROL_RECOVERY_TOLERANCE,
            "by_suite": control,
        },
    }


def most_implicated_layer(cell_records):
    """The layer whose per-cell patches recover the most, or None when nothing recovers.

    Cell granularity is what the pre-registration says carries the localization, so the
    layer is scored by the mean recovered fraction over cells rather than by the whole-layer
    control, which is flat by construction and would rank every layer equal.
    """
    by_layer = {}
    for record in cell_records:
        if np.isfinite(record["recovered_fraction"]):
            by_layer.setdefault(record["layer"], []).append(record["recovered_fraction"])
    if not by_layer:
        return None
    return int(max(by_layer, key=lambda layer: float(np.mean(by_layer[layer]))))


def implicated_head_sets(net, individual, top_k, implicated_layers):
    """The head combinations H1 to H4 point at, each carrying where it came from.

    H4 implicates heads directly, so its top-k individually significant heads are ablated
    together. H1 and H3 implicate layers rather than heads, because their localization is
    over layers and cells, so the whole of the layer each one points at is ablated as a set.
    Duplicates are dropped: two lines of evidence landing on the same heads is one
    experiment, not two. A set of one head is dropped as well, since the individual sweep
    already measured it.
    """
    candidates = []
    top = head_ablation.top_k_head_sets(individual, k=top_k)
    if top:
        candidates.append((top, f"H4 top {len(top)} individually significant heads"))
    for source, layer in sorted(implicated_layers.items()):
        if layer is None:
            continue
        heads = [(layer, h) for h in range(net.trunk.config.n_heads)]
        candidates.append((heads, f"every head of layer {layer}, the layer {source} implicates"))

    sets, seen = [], set()
    for heads, source in candidates:
        key = frozenset(heads)
        if len(heads) < 2 or key in seen:
            continue
        seen.add(key)
        sets.append({"heads": [tuple(pair) for pair in heads], "source": source})
    return sets


def run_h4(net, state, n_games, top_k, implicated_layers, device):
    """H4: mean-ablate each head, and the implicated combinations, and score it in play.

    The only metric is mean game score over the pre-registered seed set, with the ablated
    network actually playing the games, paired against the unablated network on the same
    seeds so most of the variance is the ablation rather than the dice. A head's attention
    pattern may be discussed in the write-up only if its drop's CI excludes zero, which is
    the flag every record carries.
    """
    config = state["config"]
    reward_scale = config.get("reward_scale", 128.0)
    gamma = config.get("gamma", 1.0)
    seeds = range(ABLATION_SEED_BASE, ABLATION_SEED_BASE + n_games)

    head_means = head_ablation.head_means_for(net, device=device)
    unablated, individual = head_ablation.ablation_play_strength(
        net, seeds=seeds, head_means=head_means, reward_scale=reward_scale, gamma=gamma,
        device=device)
    for record in individual:
        record["source"] = "individual head sweep"

    combos = implicated_head_sets(net, individual, top_k, implicated_layers)
    combo_records = []
    if combos:
        _, combo_records = head_ablation.ablation_play_strength(
            net, head_sets=[c["heads"] for c in combos], seeds=seeds, head_means=head_means,
            reward_scale=reward_scale, gamma=gamma, device=device)
        for record, combo in zip(combo_records, combos):
            record["source"] = combo["source"]

    records = individual + combo_records
    significant = [r for r in records if r["significant"]]
    return {
        "hypothesis": "H4 head ablations grounded in play",
        "seeds": [seeds.start, seeds.stop - 1],
        "n_games": int(n_games),
        "is_preregistered_seed_set": bool(list(seeds) == list(head_ablation.ABLATION_SEEDS)),
        "reference_boards": head_ablation.DEFAULT_REFERENCE_BOARDS,
        "unablated": {k: v for k, v in unablated.items() if k not in ("scores", "max_tiles")},
        "records": records,
        "n_significant": len(significant),
        "significant": [{"heads": r["heads"], "score_drop": r["score_drop"],
                         "score_drop_ci95": r["score_drop_ci95"], "source": r["source"]}
                        for r in sorted(significant, key=lambda r: r["score_drop"], reverse=True)],
    }


def draw_figures(h1, h2, h3, h4, figures_dir):
    """Every figure the write-up needs, drawn from the records the analyses returned."""
    os.makedirs(figures_dir, exist_ok=True)

    h1_panels = {}
    for record in h1["localization"]["per_cell"]:
        h1_panels.setdefault(record["element"], []).append(record)
    h3_panels = {}
    for suite in h3["suites"]:
        label = suite["suite"] if suite["axis"] is None else f"{suite['suite']} ({suite['axis']})"
        h3_panels[label] = suite["by_cell"]

    paths = {
        "h1_equivariance_over_training": figures.plot_equivariance_over_training(
            h1["longitudinal"], os.path.join(figures_dir, "h1_equivariance_over_training.png")),
        "h1_localization": figures.plot_localization_heatmap(
            h1_panels, os.path.join(figures_dir, "h1_localization.png"),
            "H1: where the frame matters, per layer and cell", vmax=None),
        "h2_probe_accuracy": figures.plot_probe_accuracy_by_layer(
            h2["records"], os.path.join(figures_dir, "h2_probe_accuracy_by_layer.png")),
        "h3_localization": figures.plot_localization_heatmap(
            h3_panels, os.path.join(figures_dir, "h3_localization.png"),
            "H3: fraction of the decision gap a patched cell recovers"),
        "h4_head_ablation": figures.plot_head_ablation(
            h4["records"], os.path.join(figures_dir, "h4_head_ablation.png")),
    }
    return {name: path for name, path in paths.items() if path}


def _worst_element(records, key):
    """The group element the network is least equivariant under, by the metric it reports."""
    scored = [r for r in records if r["element"] != "identity" and np.isfinite(r[key])]
    if not scored:
        return None
    # A KL is an error (bigger is worse) and an agreement is a score (smaller is worse).
    return max(scored, key=lambda r: r[key]) if key == "mean_kl" else min(scored, key=lambda r: r[key])


def build_summary(args, run, h1, h2, h3, h4, figure_paths, output_paths, wall):
    """The one file that carries the headline of every hypothesis, for the write-up to cite."""
    key = figures.equivariance_metric_key(h1["final_checkpoint"])
    worst = _worst_element(h1["final_checkpoint"], key)
    largest = max(h4["records"], key=lambda r: r["score_drop"])
    return {
        "quick": bool(args.quick),
        "run": run,
        "wall_seconds": wall,
        "sizes": {"suite_size": args.suite_size, "suite_games": args.suite_games,
                  "patch_boards": args.patch_boards, "probe_boards": args.probe_boards,
                  "pairs": args.pairs, "ablation_games": args.ablation_games,
                  "top_k": args.top_k, "alpha_scale": args.alpha_scale},
        "h1": {
            "metric": key,
            "identity_check": [r[key] for r in h1["final_checkpoint"] if r["element"] == "identity"],
            "worst_element": None if worst is None else worst["element"],
            "worst_element_value": None if worst is None else worst[key],
            "mean_over_non_identity": float(np.mean(
                [r[key] for r in h1["final_checkpoint"] if r["element"] != "identity"])),
            "n_checkpoints": len(h1["checkpoints"]),
            "control_passed": h1["localization"]["control_check"]["passed"],
            "control_expectation": h1["localization"]["control_check"]["expectation"],
        },
        "h2": {"n_probes": h2["n_probes"], "n_validated": h2["n_validated"],
               "n_negative": len(h2["negative_results"]),
               "features": h2["features"]},
        "h3": {"suites": [{"suite": s["suite"], "axis": s["axis"], "role": s["role"],
                           "mean_gap": s["mean_gap"], "readout": s["readout"]}
                          for s in h3["suites"]],
               "control_passed": h3["whole_layer_control"]["passed"]},
        "h4": {"unablated_mean_score": h4["unablated"]["mean_score"],
               "n_games": h4["n_games"],
               "is_preregistered_seed_set": h4["is_preregistered_seed_set"],
               "n_significant": h4["n_significant"],
               "largest_drop": {"heads": largest["heads"], "score_drop": largest["score_drop"],
                                "score_drop_ci95": largest["score_drop_ci95"],
                                "significant": largest["significant"]}},
        "figures": {name: paths.record(p, root=ROOT) for name, p in figure_paths.items()},
        "outputs": {name: paths.record(p, root=ROOT) for name, p in output_paths.items()},
    }


def format_summary(summary, h1, h2, h3, h4, written):
    """The text the lead reads: what was studied, what each hypothesis returned.

    `written` is the list of files this run produced, as the paths they were actually
    written to. The summary itself records them in the repository-relative form, which is
    what belongs in a result file but not what a reader needs in order to open them.
    """
    run = summary["run"]
    lines = [
        "",
        "=" * 78,
        f"Interpretability run: {run['algo']} seed {run['seed']} at {run['env_steps']:,} env steps",
        f"  selected: {run['selection']}",
        f"  checkpoint: {run['checkpoint']}",
        f"  decision readout: {run['decision_readout']}",
        "=" * 78,
    ]
    if summary["quick"]:
        lines += ["", "QUICK MODE: reduced suites and a handful of games. Not a result."]

    key = summary["h1"]["metric"]
    lines += [
        "",
        f"H1 equivariance ({key}), {h1['n_boards']} boards, "
        f"{summary['h1']['n_checkpoints']} checkpoint(s)",
        f"  identity element (must be clean): {summary['h1']['identity_check']}",
        f"  mean over the 7 non-identity elements: {summary['h1']['mean_over_non_identity']:.6f}",
        f"  least equivariant element: {summary['h1']['worst_element']} "
        f"({summary['h1']['worst_element_value']:.6f})",
        f"  whole-layer patch CONTROL (not a localization): "
        f"{'passed' if summary['h1']['control_passed'] else 'FAILED'}",
        f"    expected {summary['h1']['control_expectation']}",
    ]

    lines += ["", f"H2 probes, {h2['n_boards']} held-out boards, "
                  f"{h2['n_validated']} of {h2['n_probes']} passed causal validation"]
    for record in h2["validated"]:
        lines.append(f"  validated  {record['feature']:<24s} layer {record['layer']}  "
                     f"effect {record['effect']:+.4f} "
                     f"[{record['effect_ci95'][0]:+.4f}, {record['effect_ci95'][1]:+.4f}] "
                     f"on {record['readout']}")
    if h2["negative_results"]:
        lines.append(f"  negative results ({len(h2['negative_results'])}), reported not hidden:")
        for record in h2["negative_results"]:
            lines.append(f"    {record['feature']:<24s} layer {record['layer']}  "
                         f"score {record['test_score']:.3f} vs baseline "
                         f"{record['baseline_score']:.3f}, effect {record['effect']:+.4f} "
                         f"[{record['effect_ci95'][0]:+.4f}, {record['effect_ci95'][1]:+.4f}]")

    lines += ["", f"H3 matched pairs, {h3['n_pairs']} pairs per suite"]
    for suite in h3["suites"]:
        best = max(suite["by_cell"], key=lambda c: c["recovered_fraction"])
        axis = suite["axis"] or "n/a"
        lines.append(f"  {suite['suite']:<18s} axis {axis:<11s} gap {suite['mean_gap']:+.4f}  "
                     f"best cell: layer {best['layer']} cell {best['position']} "
                     f"recovers {best['recovered_fraction']:.3f} "
                     f"[{best['recovered_fraction_ci95'][0]:.3f}, "
                     f"{best['recovered_fraction_ci95'][1]:.3f}]")
    lines.append(f"  whole-layer patch CONTROL (must be 1.0): "
                 f"{'passed' if h3['whole_layer_control']['passed'] else 'FAILED'}")

    lines += ["", f"H4 head ablations, {h4['n_games']} games on seeds "
                  f"{h4['seeds'][0]}..{h4['seeds'][1]}"
                  f"{'' if h4['is_preregistered_seed_set'] else ' (NOT the pre-registered set)'}",
              f"  unablated mean score: {h4['unablated']['mean_score']:.1f}",
              f"  head sets whose drop CI excludes zero: {h4['n_significant']} "
              f"of {len(h4['records'])}"]
    for record in h4["significant"][:8]:
        label = figures.head_set_label(record["heads"])
        lines.append(f"    {label:<20s} drop {record['score_drop']:+.1f} "
                     f"[{record['score_drop_ci95'][0]:+.1f}, {record['score_drop_ci95'][1]:+.1f}]"
                     f"  ({record['source']})")
    if not h4["significant"]:
        lines.append("    none: no head's ablation moved play strength by CI")

    lines += ["", "Wrote:"]
    for path in written:
        lines.append(f"  {path}")
    lines.append("")
    return "\n".join(lines)


def main():
    args = parse_args()
    started = time.perf_counter()
    device = args.device or get_device()

    algo, seed, why = select_run(args.agents_eval, args.algo, args.seed)
    checkpoint_paths = find_checkpoints(args.runs_dir, algo, seed)
    final_path = args.checkpoint or checkpoint_paths[-1]

    net, state = hooks.load_net_from_checkpoint(final_path, device=device)
    is_policy = hooks.is_policy_net(net)
    run = {
        "algo": state["algo"],
        "seed": int(state["seed"]),
        "checkpoint": paths.record(final_path, base=args.runs_dir),
        "env_steps": int(state["env_steps"]),
        "selection": why,
        "device": str(device),
        "decision_readout": ("masked action logits (PPO)" if is_policy
                             else "greedy one-ply afterstate value (TD)"),
        "n_checkpoints": len(checkpoint_paths),
    }
    print(f"Studying {run['algo']} seed {run['seed']} at {run['env_steps']:,} env steps "
          f"on {device}\n  {why}", flush=True)
    if args.quick:
        print("  QUICK MODE: reduced suites, not a result", flush=True)
    if args.ablation_games != PREREGISTERED_ABLATION_GAMES:
        print(f"  note: --ablation-games {args.ablation_games} is not the pre-registered 200",
              flush=True)

    suite = suites.sample_board_suite(n_boards=args.suite_size, seed=H1_SUITE_SEED,
                                      n_games=args.suite_games)
    patch_boards = suite[:args.patch_boards]
    probe_boards = suites.sample_board_suite(n_boards=args.probe_boards, seed=H2_SUITE_SEED,
                                             n_games=args.suite_games)

    print("H1 equivariance ...", flush=True)
    h1 = run_h1(net, state, checkpoint_paths, final_path, suite, patch_boards, device,
                args.runs_dir)
    print("H2 probes ...", flush=True)
    h2 = run_h2(net, probe_boards, device, args.alpha_scale, seed)
    print("H3 matched pairs ...", flush=True)
    h3 = run_h3(net, args.pairs, device)
    print("H4 head ablations ...", flush=True)
    implicated = {
        "H1": most_implicated_layer(h1["localization"]["per_cell"]),
        "H3": most_implicated_layer([c for s in h3["suites"] for c in s["by_cell"]]),
    }
    h4 = run_h4(net, state, args.ablation_games, args.top_k, implicated, device)
    h4["layers_implicated_by_h1_h3"] = implicated

    for payload in (h1, h2, h3, h4):
        payload["run"] = run
        payload["quick"] = bool(args.quick)

    output_paths = {
        "h1_equivariance": write_json(h1, os.path.join(args.out_dir, "h1_equivariance.json")),
        "h2_probes": write_json(h2, os.path.join(args.out_dir, "h2_probes.json")),
        "h3_matched_pairs": write_json(h3, os.path.join(args.out_dir, "h3_matched_pairs.json")),
        "h4_head_ablation": write_json(h4, os.path.join(args.out_dir, "h4_head_ablation.json")),
        # Named before it is written so the summary lists every file this run produced,
        # itself included, rather than everything except the one being read.
        "interp_summary": os.path.join(args.out_dir, "interp_summary.json"),
    }
    figure_paths = draw_figures(h1, h2, h3, h4, args.figures_dir)

    summary = build_summary(args, run, h1, h2, h3, h4, figure_paths, output_paths,
                            time.perf_counter() - started)
    write_json(summary, output_paths["interp_summary"])

    print(format_summary(summary, h1, h2, h3, h4,
                         list(output_paths.values()) + list(figure_paths.values())))


if __name__ == "__main__":
    main()
