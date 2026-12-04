"""H3: board pairs differing in exactly one declared feature, and where that difference bites.

Patching between two arbitrary boards tells you where information flows, not what the
information is about, because arbitrary boards differ in everything at once. The
pre-registration therefore asks for constructed pairs that differ in exactly one declared
feature and are otherwise as similar as can be built, so that the activation difference
between the two runs is about that feature and close to nothing else. Then patching the
clean run into the corrupted run, layer by layer and cell by cell, says where the network
is carrying it.

Primary suite: merge availability in one chosen direction. One fact about the game shapes
this suite and is worth stating plainly, because it is easy to write a generator that
quietly asks for the impossible. Whether a merge is available is a property of an axis,
not of a direction: moving up and moving down merge the same vertical pairs, and moving
left and right merge the same horizontal pairs, so merge availability up always equals
merge availability down. It is checked over 180k boards in tests/test_interp_probes.py
rather than argued for here. A pair that flips merge availability for "up" therefore flips
it for "down" too, and there is no board pair that does otherwise. The declared feature is
consequently the availability of a merge on the chosen direction's axis, held against the
other axis, which is the strongest single-feature control the game permits.

The two boards differ in a single cell, and the generator holds constant, by rejection
against the environment itself rather than by argument: the empty-cell count (both values
are nonzero), the legal move mask, the position of the max tile, and merge availability on
the other axis. Row and column monotonicity are not held constant, because a single cell
edit that flips a merge almost always disturbs the ordering of its line; that is a stated
limit of the suite, not a silent one.

Secondary suite: max tile in a corner or not. The two boards are one transposition apart,
so they hold exactly the same multiset of tiles and the same number of empty cells, and
the only difference is whether the largest tile sits in a corner or on a non-corner cell.
The generator also requires both boards to have the same legal moves.

Both suites are reproducible from a seed, and both are built from real played positions
(rl2048.interp.suites) rather than from noise, so the base boards look like 2048.

The metric is the fraction of the clean-to-corrupted readout gap that a patch recovers,
which is (patched minus corrupted) over (clean minus corrupted). It is computed as a ratio
of means over the pair suite with a bootstrap CI, resampling pairs and recomputing both
means together, because per-pair ratios explode on the pairs whose gap is near zero.
There is a free control in this design: patching a whole layer must recover the entire gap
by construction, since the readout reads only the final residual stream, so a whole-layer
sweep that does not come back at 1.0 means the patching path itself is broken.
"""

from dataclasses import dataclass

import numpy as np

from .. import env
from . import hooks
from . import suites
from .probes import CORNER_CELLS, merge_available, max_tile_position
from .stats import bootstrap_ci_ratio_of_means

# Tile exponents a generated cell may take: 2 up to 2048. Larger values would create a new
# max tile and be rejected by the max-tile invariant anyway.
CANDIDATE_EXPONENTS = tuple(range(1, 12))

# Base boards are drawn from played games offset from the interp suite base, so a pair
# suite and an analysis suite never share positions. The offset is applied on top of
# suites.SUITE_SEED_BASE rather than on top of the caller's seed alone: resolving from the
# held-out base means even the default seed of 0 lands on held-out games. An earlier
# version added the offset to the raw seed, which put the default suite on game seeds
# 500..531, inside the frozen eval set. suites.assert_seeds_held_out now refuses that
# outright, and resolving from the base means no caller has to know to avoid it.
PAIR_SEED_OFFSET = 500

# The two directions that share an axis. Merge availability is identical within an axis
# (see the module docstring), so a merge pair is defined against the axis and the readout
# is taken on the single direction the caller asked about.
AXIS_OF = {env.UP: (env.UP, env.DOWN), env.DOWN: (env.UP, env.DOWN),
           env.LEFT: (env.LEFT, env.RIGHT), env.RIGHT: (env.LEFT, env.RIGHT)}

DIRECTION_NAMES = ("up", "down", "left", "right")

# The axis each direction belongs to. A merge suite differs in an axis fact, so a result
# about one is reported against the axis; the direction's only job is to name the readout
# the pair is supposed to move. Keeping the mapping here means the write-up never has to
# infer it from a suite name.
AXIS_NAMES = {env.UP: "vertical", env.DOWN: "vertical",
              env.LEFT: "horizontal", env.RIGHT: "horizontal"}


@dataclass(frozen=True)
class PairSuite:
    """A suite of matched board pairs and what the pairs are about.

    clean and corrupted are (N, 4, 4) and line up pair by pair. feature names the single
    thing that differs. action is the direction the feature concerns, which is what a
    policy net's readout should respond to, or None when the feature is not about one
    direction.
    """

    name: str
    feature: str
    clean: np.ndarray
    corrupted: np.ndarray
    action: int
    seed: int

    def __len__(self):
        return self.clean.shape[0]


def _base_boards(n_boards, seed):
    """Real played positions to build pairs from, always on held-out games."""
    base = suites.SUITE_SEED_BASE + PAIR_SEED_OFFSET + seed
    return suites.sample_board_suite(n_boards=n_boards, seed=base, n_games=32)


def _single_cell_candidates(board):
    """Every board one cell edit away, with the features the invariant checks.

    Returns (cells, values, merges, legal, max_pos) over the 16 by len(CANDIDATE_EXPONENTS)
    candidates, all evaluated by the environment rather than by reasoning about it.
    """
    values = np.asarray(CANDIDATE_EXPONENTS, dtype=np.int8)
    n = 16 * values.size
    boards = np.repeat(board[None], n, axis=0)
    flat = boards.reshape(n, 16)
    cells = np.repeat(np.arange(16), values.size)
    vals = np.tile(values, 16)
    flat[np.arange(n), cells] = vals
    return cells, vals, merge_available(boards), env.legal_moves(boards), max_tile_position(boards)


def _merge_pair_candidates(board, direction):
    """Accepted (cell, clean_value, corrupted_value) triples for one base board.

    A triple is accepted when replacing that one cell with clean_value gives a merge on the
    direction's axis and corrupted_value does not, while the legal mask, the max-tile
    position and merge availability on the other axis all stay put.
    """
    cells, values, merges, legal, max_pos = _single_cell_candidates(board)
    axis = list(AXIS_OF[direction])
    other_axis = [a for a in range(4) if a not in axis]
    accepted = []
    for cell in range(16):
        idx = np.where(cells == cell)[0]
        with_merge = [i for i in idx if merges[i, direction]]
        without = [i for i in idx if not merges[i, direction]]
        for i in with_merge:
            for j in without:
                if (np.array_equal(merges[i, other_axis], merges[j, other_axis])
                        and np.array_equal(legal[i], legal[j])
                        and max_pos[i] == max_pos[j]):
                    accepted.append((cell, int(values[i]), int(values[j])))
    return accepted


def merge_pairs(n_pairs, direction, seed=0, n_base=256):
    """Pairs that differ only in whether a merge is available on one axis.

    The clean board of every pair has the merge and the corrupted board does not, so the
    readout gap has a declared direction: a network that uses the feature should prefer the
    named action more on the clean board. The direction argument picks the axis the boards
    differ on and the action the readout watches; up and down give the same board feature
    and different readouts, which is exactly the asymmetry worth testing.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    bases = _base_boards(n_base, seed)
    clean, corrupted = [], []
    for base in bases:
        if len(clean) == n_pairs:
            break
        accepted = _merge_pair_candidates(base, direction)
        if not accepted:
            continue
        cell, clean_value, corrupted_value = accepted[rng.integers(len(accepted))]
        a = base.copy()
        b = base.copy()
        a.reshape(16)[cell] = clean_value
        b.reshape(16)[cell] = corrupted_value
        clean.append(a)
        corrupted.append(b)
    if len(clean) < n_pairs:
        raise ValueError(
            f"only built {len(clean)} of {n_pairs} merge pairs for direction {direction}; "
            "raise n_base"
        )
    return PairSuite(
        name=f"merge_{DIRECTION_NAMES[direction]}",
        feature="merge_availability",
        clean=np.stack(clean).astype(np.int8),
        corrupted=np.stack(corrupted).astype(np.int8),
        action=direction,
        seed=seed,
    )


def _swap(board, i, j):
    out = board.copy()
    flat = out.reshape(16)
    flat[i], flat[j] = flat[j], flat[i]
    return out


def corner_pairs(n_pairs, seed=0, n_base=256):
    """Pairs holding the same tiles, with the max tile in a corner or off it.

    The clean board has the largest tile in a corner, which is the shape every strong 2048
    player keeps, and the corrupted board is the same board with that tile transposed onto
    a non-corner cell. Base boards whose largest tile is not unique are skipped, since
    "where the max tile is" would not be a single fact about them.
    """
    rng = np.random.Generator(np.random.PCG64(seed + 1))
    bases = _base_boards(n_base, seed + 1)
    non_corners = [c for c in range(16) if c not in CORNER_CELLS]
    clean, corrupted = [], []
    for base in bases:
        if len(clean) == n_pairs:
            break
        flat = base.reshape(16)
        peak = np.where(flat == flat.max())[0]
        if peak.size != 1 or flat.max() == 0:
            continue
        corner = int(CORNER_CELLS[rng.integers(len(CORNER_CELLS))])
        a = _swap(base, int(peak[0]), corner)
        b = _swap(a, corner, int(non_corners[rng.integers(len(non_corners))]))
        if not np.array_equal(env.legal_moves(a[None]), env.legal_moves(b[None])):
            continue
        clean.append(a)
        corrupted.append(b)
    if len(clean) < n_pairs:
        raise ValueError(f"only built {len(clean)} of {n_pairs} corner pairs; raise n_base")
    return PairSuite(
        name="max_tile_corner",
        feature="max_tile_in_corner",
        clean=np.stack(clean).astype(np.int8),
        corrupted=np.stack(corrupted).astype(np.int8),
        action=-1,
        seed=seed,
    )


def check_pair_invariants(suite):
    """Prove a pair suite really differs in one feature, and raise the moment it does not.

    This is run over the generated suite rather than trusted from the generator, because
    the whole of H3 rests on the pairs being what they claim to be.
    """
    clean, corrupted = suite.clean, suite.corrupted
    if clean.shape != corrupted.shape:
        raise AssertionError("clean and corrupted suites do not line up")
    differing = (clean.reshape(-1, 16) != corrupted.reshape(-1, 16)).sum(axis=1)

    if suite.feature == "merge_availability":
        if not np.all(differing == 1):
            raise AssertionError("merge pairs must differ in exactly one cell")
        if not np.array_equal((clean.reshape(-1, 16) == 0).sum(axis=1),
                              (corrupted.reshape(-1, 16) == 0).sum(axis=1)):
            raise AssertionError("merge pairs must have the same number of empty cells")
        clean_merges, corrupted_merges = merge_available(clean), merge_available(corrupted)
        axis = AXIS_OF[suite.action]
        if not np.all(clean_merges[:, axis]):
            raise AssertionError("every clean board must have the declared merge")
        if np.any(corrupted_merges[:, axis]):
            raise AssertionError("no corrupted board may have the declared merge")
        for a in range(4):
            if a in axis:
                continue
            if not np.array_equal(clean_merges[:, a], corrupted_merges[:, a]):
                raise AssertionError(f"merge availability on the other axis differs too ({a})")
        if not np.array_equal(max_tile_position(clean), max_tile_position(corrupted)):
            raise AssertionError("the max tile moved between the pair")
    elif suite.feature == "max_tile_in_corner":
        if not np.all(differing == 2):
            raise AssertionError("corner pairs must be one transposition apart")
        if not np.array_equal(np.sort(clean.reshape(-1, 16), axis=1),
                              np.sort(corrupted.reshape(-1, 16), axis=1)):
            raise AssertionError("corner pairs must hold the same multiset of tiles")
        corners = np.asarray(CORNER_CELLS)
        if not np.all(np.isin(max_tile_position(clean), corners)):
            raise AssertionError("every clean board must have its max tile in a corner")
        if np.any(np.isin(max_tile_position(corrupted), corners)):
            raise AssertionError("no corrupted board may have its max tile in a corner")
    else:
        raise ValueError(f"no invariant declared for feature {suite.feature}")

    if not np.array_equal(env.legal_moves(clean), env.legal_moves(corrupted)):
        raise AssertionError("a pair does not share its legal moves")
    return True


def pair_readout(net, suite):
    """The decision-relevant scalar this suite is about, as a callable on a net output.

    For a policy net and a suite about one direction, that is the contrast between that
    action's logit and the mean of the others, which is what the feature should move. For a
    value net, or a suite not about a direction, it is the value. Returns (readout, name).
    """
    if hooks.is_policy_net(net) and suite.action >= 0:
        action = suite.action

        def logit_readout(out):
            logits = out[0].detach().float().cpu().numpy()
            return logits[:, action] - np.delete(logits, action, axis=1).mean(axis=1)

        return logit_readout, f"logit:{action}"

    def value_readout(out):
        value = out[1] if isinstance(out, tuple) else out
        return value.detach().float().cpu().numpy()

    return value_readout, "value"


def localize(net, suite, layers=None, positions=None, device=None, whole_layer_control=True):
    """Patch clean activations into the corrupted run and report what that recovers.

    Returns a dict holding the readout gap the suite produces, a per (layer, cell) table of
    recovered fractions with bootstrap CIs, and the whole-layer control, which must come
    back at 1.0 at every layer because the head reads only the final residual stream.
    A recovered fraction near 1 at one cell says the network is carrying the feature there;
    near 0 says it is not.
    """
    device = device or hooks.net_device(net)
    check_pair_invariants(suite)
    readout, readout_name = pair_readout(net, suite)

    clean_value = readout(hooks.run_with_interventions(net, suite.clean, device=device))
    corrupted_value = readout(hooks.run_with_interventions(net, suite.corrupted, device=device))
    gap = clean_value - corrupted_value

    residuals = hooks.capture_residuals(net, suite.clean, device=device)
    n_layers = net.trunk.config.n_layers
    n_positions = net.trunk.config.n_positions
    layers = list(range(n_layers)) if layers is None else list(layers)
    positions = list(range(n_positions)) if positions is None else list(positions)

    def recovered(patched_value):
        moved = patched_value - corrupted_value
        point, lo, hi = bootstrap_ci_ratio_of_means(moved, gap)
        return point, lo, hi, float(moved.mean())

    by_cell = []
    for layer in layers:
        for position in positions:
            patches = {layer: ([position], residuals[layer][:, [position], :])}
            out = hooks.run_with_interventions(net, suite.corrupted, patches=patches,
                                               device=device)
            point, lo, hi, moved = recovered(readout(out))
            by_cell.append({
                "layer": int(layer),
                "position": int(position),
                "recovered_fraction": point,
                "recovered_fraction_ci95": [lo, hi],
                "mean_readout_moved": moved,
            })

    by_layer = []
    if whole_layer_control:
        for layer in layers:
            patches = {layer: (None, residuals[layer])}
            out = hooks.run_with_interventions(net, suite.corrupted, patches=patches,
                                               device=device)
            point, lo, hi, moved = recovered(readout(out))
            by_layer.append({
                "layer": int(layer),
                "recovered_fraction": point,
                "recovered_fraction_ci95": [lo, hi],
                "mean_readout_moved": moved,
            })

    return {
        "suite": suite.name,
        "feature": suite.feature,
        "n_pairs": len(suite),
        "readout": readout_name,
        "mean_clean_readout": float(clean_value.mean()),
        "mean_corrupted_readout": float(corrupted_value.mean()),
        "mean_gap": float(gap.mean()),
        "by_cell": by_cell,
        "by_layer": by_layer,
    }
