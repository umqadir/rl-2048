"""Evaluate the n-tuple runs and the stage-1 checkpoints on the stage-2 seed set.

Example:
  python scripts/18_eval_ntuple.py --runs-dir $RL2048_RUNS_DIR

Stage 2, post-registration. Every game played here uses spawn seeds 3000 to 3999, which are
disjoint from the registered evaluation's seeds 0 to 999. The registered set stays
uncontaminated and the stage-2 comparison gets a measurement of its own; no number in
results/ outside results/stage2/ is read or written.

Everything else is the frozen protocol, unchanged and reused rather than reimplemented:
rl2048.evaluate plays 1,000 games, action selection is deterministic, illegal moves are
masked, and the metrics are the same estimators with the same fixed bootstrap seed. The
stage-1 transformer checkpoints are replayed on the stage-2 seeds by the same
rl2048.agents adapters the registered evaluation used, so the n-tuple and the transformer
are measured on identical games and a difference between them can carry an interval.

Output is results/stage2/ntuple_eval.json, one entry per agent, holding the whole metrics
dict including the per-game score and max-tile arrays the report pools from.
"""

import argparse
import glob
import json
import os
import re
import time

from rl2048 import agents
from rl2048 import baselines
from rl2048 import evaluate
from rl2048 import ntuple
from rl2048 import paths
from rl2048.model import get_device

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
STAGE2_DIR = os.path.join(RESULTS_DIR, "stage2")

DEFAULT_RUNS_DIR = os.path.expanduser("~/ml-data/rl-2048/runs")
DEFAULT_WEIGHT_DIR = os.path.expanduser("~/ml-data/rl-2048/stage2/ntuple")

# Fresh seeds. Stage 1 used 0..999; stage 2 uses 3000..3999 so the registered set is never
# played again and the stage-2 numbers are an independent measurement.
STAGE2_SEEDS = range(3000, 4000)

_TRANSFORMER_RUN = re.compile(r"^(?P<algo>ppo|td)_seed(?P<seed>\d+)$")
_NTUPLE_RUN = re.compile(r"^ntuple_(?P<patterns>[0-9a-z]+)_seed(?P<seed>\d+)\.npz$")

TRANSFORMER_LOADERS = {"ppo": agents.load_ppo_policy, "td": agents.load_td_policy}

SCRIPTED = {
    "random": baselines.random_legal,
    "greedy_merge": baselines.greedy_merge,
    "expectimax_d2": baselines.expectimax_d2,
    "expectimax_d3": baselines.expectimax_d3,
}


def find_ntuple_runs(weight_dir):
    """Every ntuple_{patterns}_seed{seed}.npz weight file, sorted by pattern set then seed."""
    runs = []
    for path in sorted(glob.glob(os.path.join(weight_dir, "ntuple_*_seed*.npz"))):
        match = _NTUPLE_RUN.match(os.path.basename(path))
        if match:
            runs.append((match.group("patterns"), int(match.group("seed")), path))
    return sorted(runs, key=lambda r: (r[0], r[1]))


def find_transformer_runs(runs_dir):
    """Every stage-1 run directory and its final checkpoint (highest env step, not latest.pt)."""
    runs = []
    for path in sorted(glob.glob(os.path.join(runs_dir, "*"))):
        match = _TRANSFORMER_RUN.match(os.path.basename(path))
        if not match or not os.path.isdir(path):
            continue
        checkpoints = sorted(glob.glob(os.path.join(path, "ckpt_*.pt")))
        if checkpoints:
            runs.append((match.group("algo"), int(match.group("seed")), checkpoints[-1]))
    return runs


def env_steps_of(path):
    return int(re.search(r"ckpt_(\d+)\.pt$", os.path.basename(path)).group(1))


def write_out(path, seeds, entries):
    """Write the whole evaluation file. Called after every agent so a kill costs one agent."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump({
            "stage": 2,
            "note": ("post-registration; spawn seeds 3000..3999, disjoint from the registered "
                     "evaluation seeds 0..999. Frozen harness, deterministic action selection, "
                     "illegal moves masked."),
            "eval_seeds": [seeds.start, seeds.stop],
            "n_games": len(seeds),
            "entries": entries,
        }, f, indent=2)


def play(name, policy, seeds, entry):
    start = time.perf_counter()
    metrics = evaluate.evaluate(policy, seeds=seeds)
    entry["wall_seconds"] = time.perf_counter() - start
    entry["metrics"] = metrics
    print(f"  {name:<20s} mean={metrics['mean_score']:>9.1f} "
          f"[{metrics['mean_score_ci95'][0]:.0f}, {metrics['mean_score_ci95'][1]:.0f}]  "
          f"P(>=2048)={metrics['p_reach_2048']:.3f}  "
          f"({entry['wall_seconds'] / 60:.1f} min)", flush=True)
    return entry


def main():
    parser = argparse.ArgumentParser(
        description="Stage-2 evaluation of the n-tuple baseline and the stage-1 checkpoints.")
    parser.add_argument("--weight-dir", default=DEFAULT_WEIGHT_DIR)
    parser.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR,
                        help="stage-1 checkpoints; skipped with a message if absent")
    parser.add_argument("--out", default=os.path.join(STAGE2_DIR, "ntuple_eval.json"))
    parser.add_argument("--first-seed", type=int, default=STAGE2_SEEDS.start)
    parser.add_argument("--n-games", type=int, default=len(STAGE2_SEEDS))
    parser.add_argument("--baselines", nargs="*", default=[], choices=sorted(SCRIPTED),
                        help="scripted baselines to replay on the stage-2 seeds")
    parser.add_argument("--skip-ntuple", action="store_true")
    parser.add_argument("--skip-transformer", action="store_true")
    parser.add_argument("--refresh", action="store_true",
                        help="replay agents already present in --out instead of keeping them")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    seeds = range(args.first_seed, args.first_seed + args.n_games)
    if args.first_seed < 1000:
        raise SystemExit("stage 2 must not replay the registered evaluation seeds 0..999")

    # A full pass is hours of play on a shared machine, and the n-tuple runs finish at
    # different times, so an existing output file is extended rather than replaced: an agent
    # already measured on this seed set is kept unless --refresh asks for it again. The seed
    # set of the existing file has to match, otherwise two protocols would end up in one file.
    existing = {}
    if os.path.exists(args.out) and not args.refresh:
        with open(args.out) as f:
            previous = json.load(f)
        if previous.get("eval_seeds") != [seeds.start, seeds.stop]:
            raise SystemExit(f"{args.out} holds seeds {previous.get('eval_seeds')}, "
                             f"not [{seeds.start}, {seeds.stop}]; pass --refresh or a new --out")
        existing = previous.get("entries", {})
        print(f"keeping {len(existing)} agents already in {args.out}", flush=True)

    entries = dict(existing)

    def pending(name):
        return name not in entries

    ntuple_runs = [] if args.skip_ntuple else find_ntuple_runs(args.weight_dir)
    if not ntuple_runs and not args.skip_ntuple and not entries:
        raise SystemExit(f"no ntuple_*_seed*.npz weight files under {args.weight_dir}; "
                         f"run scripts/17_train_ntuple.py first")
    todo = [r for r in ntuple_runs if pending(f"ntuple_{r[0]}_seed{r[1]}")]
    if todo:
        print(f"n-tuple runs ({len(todo)}), seeds {seeds.start}..{seeds.stop - 1}:", flush=True)
    for pattern_set, seed, path in todo:
        network = ntuple.NTupleNetwork.load(path)
        name = f"ntuple_{pattern_set}_seed{seed}"
        entries[name] = play(name, network.policy(), seeds, {
            "family": "ntuple",
            "algo": f"ntuple_{pattern_set}",
            "seed": seed,
            "pattern_set": pattern_set,
            "n_features": network.n_features,
            "n_weights": network.n_weights,
            "occupancy": network.occupancy(),
            "source": paths.record(path, base=args.weight_dir),
        })
        write_out(args.out, seeds, entries)

    if not args.skip_transformer:
        transformer_runs = [r for r in find_transformer_runs(args.runs_dir)
                            if pending(f"{r[0]}_seed{r[1]}")]
        if not transformer_runs:
            print(f"\nno stage-1 checkpoints left to evaluate under {args.runs_dir}", flush=True)
        else:
            device = args.device or get_device()
            print(f"\nstage-1 checkpoints ({len(transformer_runs)}) on device {device}:",
                  flush=True)
            for algo, seed, path in transformer_runs:
                name = f"{algo}_seed{seed}"
                policy = TRANSFORMER_LOADERS[algo](path, device=device)
                entries[name] = play(name, policy, seeds, {
                    "family": "transformer",
                    "algo": algo,
                    "seed": seed,
                    "env_steps": env_steps_of(path),
                    "source": paths.record(path, base=args.runs_dir),
                })
                write_out(args.out, seeds, entries)

    todo = [name for name in args.baselines if pending(name)]
    if todo:
        print(f"\nscripted baselines ({len(todo)}):", flush=True)
        for name in todo:
            entries[name] = play(name, SCRIPTED[name], seeds, {
                "family": "baseline",
                "algo": name,
                "seed": None,
            })
            write_out(args.out, seeds, entries)

    write_out(args.out, seeds, entries)
    print(f"\nWrote {args.out} ({len(entries)} agents)", flush=True)


if __name__ == "__main__":
    main()
