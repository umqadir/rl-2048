"""H2: linear probes for pre-declared board features, and the interventions that validate them.

A linear probe that decodes a board feature from the residual stream shows the feature is
linearly available, not that the network uses it. Reading is cheap and the trunk is wide,
so something will always decode. The pre-registration therefore counts a probe as a
finding only when an intervention along the probe direction moves the decision the
predicted way with a bootstrap CI that excludes zero. That is the bar enforced here, and
probes that fail it come back as explicit negative results rather than quietly disappearing.

The features are the ones declared in the pre-registration and are not chosen after
looking at anything: empty-cell count, max-tile position, merge availability by axis, and
row and column monotonicity. Each has a small ground-truth function below, computed from
the board rather than learned, and each carries a written hypothesis about which way the
decision should move if the network really uses it.

Merge availability is declared by axis rather than by direction, which is what the
pre-registration's inline correction requires. Moving up and moving down merge the same
vertically adjacent pairs, so the two directions read one fact off the board and a probe
target named for a direction would claim an independence the game does not have. The
distinction still has causal teeth, and that is why an axis spec carries a secondary
readout: one axis-level feature has to feed the up logit and the down logit, which are two
separate decisions, and whether it feeds both is a question the probe can answer.

Activations. Probes are trained on the mean-pooled residual stream of a layer by default,
because that is what the heads actually read: the trunk mean-pools its final residual
stream and both heads are linear on the pooled vector. It also makes the intervention
clean, since adding a vector to every cell shifts the pooled vector by exactly that
vector, so the direction that is probed is the direction that is pushed. Per-position
activations are available by passing pooled=False, which asks the different question of
where on the board a feature is represented.

Intervention size. The probe direction is normalized and scaled by the typical size of the
residual stream at that layer (alpha_scale times the mean L2 norm per cell), so one
alpha_scale means a push comparable to the signal already there. The effect is measured
as the readout under +alpha minus the readout under -alpha on the same board, which is
paired and cancels the board's own baseline.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from .. import env
from . import hooks
from .stats import bootstrap_ci_mean, ci_excludes_zero

# Ridge penalty for the least-squares probes. Small enough not to shrink a real signal,
# large enough that a rank-deficient activation block still inverts.
RIDGE_LAMBDA = 1.0

# Full-batch Adam settings for the logistic probes. Fixed so a probe is reproducible.
LOGISTIC_STEPS = 400
LOGISTIC_LR = 0.05
LOGISTIC_WEIGHT_DECAY = 1e-4

# Flat indices of the four corners, row-major, used by the max-tile-position hypothesis.
CORNER_CELLS = (0, 3, 12, 15)

# The two axes a merge can be available on, and the directions that share each one. Both
# directions of an axis merge the same adjacent pairs, so either one computes the axis fact.
MERGE_AXES = {"vertical": (env.UP, env.DOWN), "horizontal": (env.LEFT, env.RIGHT)}


def empty_count(boards):
    """Number of empty cells, the classic 2048 danger signal."""
    return (boards.reshape(boards.shape[0], 16) == 0).sum(axis=1).astype(np.float64)


def max_tile_position(boards):
    """Flat row-major index of the largest tile. Ties go to the lowest index."""
    return boards.reshape(boards.shape[0], 16).argmax(axis=1).astype(np.int64)


def merge_available(boards):
    """(B, 4) bool: does moving in direction d merge at least one pair?

    A merge always pays a merge reward, and nothing else does, so a positive reward for a
    direction is exactly a merge in that direction.

    Worth knowing before reading any per-direction result: this is a property of an axis,
    not of a direction. Moving up and moving down merge the same vertical pairs, so column
    0 and column 1 of this array are always identical, as are columns 2 and 3 for the
    horizontal pairs. Four booleans come back because callers index by action, but there
    are only two independent facts in them, which is why the declared probes above are the
    two axes rather than the four directions.
    """
    out = np.zeros((boards.shape[0], 4), dtype=bool)
    for a in range(4):
        _, reward, _ = env.move(boards, a)
        out[:, a] = reward > 0
    return out


def merge_available_on_axis(axis):
    """Ground-truth function for one axis's merge availability.

    The axis is the honest unit, per the docstring above and the pre-registration's
    correction: both of an axis's directions read the same fact, so the first of them
    computes it and the probe target is named for the axis rather than for a direction.
    """
    return lambda boards: merge_available(boards)[:, MERGE_AXES[axis][0]].astype(np.float64)


def monotonic_row_count(boards):
    """How many of the four rows are ordered, counting ties, either way round (0 to 4)."""
    diffs = np.diff(boards.astype(np.int16), axis=2)
    return ((diffs <= 0).all(axis=2) | (diffs >= 0).all(axis=2)).sum(axis=1).astype(np.float64)


def monotonic_col_count(boards):
    """How many of the four columns are ordered, counting ties, either way round (0 to 4)."""
    diffs = np.diff(boards.astype(np.int16), axis=1)
    return ((diffs <= 0).all(axis=1) | (diffs >= 0).all(axis=1)).sum(axis=1).astype(np.float64)


@dataclass(frozen=True)
class ProbeSpec:
    """One declared feature: how to compute it, how to probe it, and what it predicts.

    readout names the decision-relevant quantity the intervention should move: "value" for
    the state or afterstate value, or "logit:d" for the contrast between action d's logit
    and the mean of the others. predicted_sign is +1 when more of the feature should raise
    the readout. hypothesis says the same thing in words, and is carried into the results so
    a negative result is legible without this file.

    secondary_readouts names the other decisions the same feature is supposed to feed. One
    axis-level merge feature has to move both of its axis's logits, and those are two
    separate decisions the network makes, so the second one is read with the same probe
    direction rather than with a second probe that would only refit the same target.
    """

    name: str
    target: Callable
    task: str                 # "regression", "binary" or "multiclass"
    readout: str
    hypothesis: str
    n_classes: int = 1
    predicted_sign: float = 1.0
    secondary_readouts: tuple = ()


PROBE_SPECS = (
    ProbeSpec(
        name="empty_count", target=empty_count, task="regression", readout="value",
        hypothesis="More empty cells means more room and less danger, so the value should rise.",
    ),
    ProbeSpec(
        name="max_tile_position", target=max_tile_position, task="multiclass", n_classes=16,
        readout="value",
        hypothesis="Pushing the max tile toward a corner should raise the value, the standard "
                   "2048 shape that keeps the big tile out of the way.",
    ),
    ProbeSpec(
        name="merge_axis_vertical", target=merge_available_on_axis("vertical"), task="binary",
        readout="logit:0", secondary_readouts=("logit:1",),
        hypothesis="A merge available on the vertical axis should favour the vertical actions, "
                   "and it has to favour both of them: up and down are separate decisions fed "
                   "by the one fact that a vertical pair can merge.",
    ),
    ProbeSpec(
        name="merge_axis_horizontal", target=merge_available_on_axis("horizontal"), task="binary",
        readout="logit:2", secondary_readouts=("logit:3",),
        hypothesis="A merge available on the horizontal axis should favour the horizontal "
                   "actions, and it has to favour both of them: left and right are separate "
                   "decisions fed by the one fact that a horizontal pair can merge.",
    ),
    ProbeSpec(
        name="row_monotonicity", target=monotonic_row_count, task="regression", readout="value",
        hypothesis="More ordered rows is a better shaped board, so the value should rise.",
    ),
    ProbeSpec(
        name="col_monotonicity", target=monotonic_col_count, task="regression", readout="value",
        hypothesis="More ordered columns is a better shaped board, so the value should rise.",
    ),
)


def layer_activations(net, boards, pooled=True, device=None, batch_size=512):
    """Per-layer residual stream over a board set, as a list of numpy arrays.

    Shapes are (B, d_model) when pooled, which is the default and what the heads read, and
    (B, 16, d_model) otherwise. Batching keeps a large suite off the accelerator at once.
    """
    device = device or hooks.net_device(net)
    chunks = []
    for start in range(0, boards.shape[0], batch_size):
        residuals = hooks.capture_residuals(net, boards[start:start + batch_size], device=device)
        chunks.append([r.mean(dim=1) if pooled else r for r in residuals])
    n_layers = len(chunks[0])
    return [torch.cat([c[layer] for c in chunks], dim=0).float().cpu().numpy()
            for layer in range(n_layers)]


def _split(n, train_frac, seed):
    """Seeded train/test split of board indices, so a probe never scores on its own data."""
    rng = np.random.Generator(np.random.PCG64(seed))
    order = rng.permutation(n)
    cut = int(round(train_frac * n))
    return order[:cut], order[cut:]


def _fit_ridge(x, y):
    """Closed-form ridge regression with a bias column. Returns (weights, bias)."""
    design = np.concatenate([x, np.ones((x.shape[0], 1))], axis=1)
    gram = design.T @ design + RIDGE_LAMBDA * np.eye(design.shape[1])
    solution = np.linalg.solve(gram, design.T @ y)
    return solution[:-1], float(solution[-1])


def _fit_logistic(x, y, n_classes, seed):
    """Full-batch logistic or softmax regression in torch. Returns (weights, bias).

    Weights come back as (d,) for the binary case and (n_classes, d) for the multiclass
    case. Initialization is at zero and the optimizer is fixed, so the fit is deterministic
    and needs no seed of its own beyond the split; the argument is kept for symmetry with
    the ridge path and future changes.
    """
    features = torch.from_numpy(x).float()
    outputs = 1 if n_classes <= 2 else n_classes
    layer = torch.nn.Linear(features.shape[1], outputs)
    torch.nn.init.zeros_(layer.weight)
    torch.nn.init.zeros_(layer.bias)
    optimizer = torch.optim.Adam(layer.parameters(), lr=LOGISTIC_LR,
                                 weight_decay=LOGISTIC_WEIGHT_DECAY)
    if outputs == 1:
        targets = torch.from_numpy(y).float()
        loss_fn = lambda pred: torch.nn.functional.binary_cross_entropy_with_logits(
            pred.squeeze(-1), targets)
    else:
        targets = torch.from_numpy(y).long()
        loss_fn = lambda pred: torch.nn.functional.cross_entropy(pred, targets)
    for _ in range(LOGISTIC_STEPS):
        optimizer.zero_grad()
        loss = loss_fn(layer(features))
        loss.backward()
        optimizer.step()
    weight = layer.weight.detach().numpy()
    bias = layer.bias.detach().numpy()
    return (weight[0], float(bias[0])) if outputs == 1 else (weight, bias)


def _score(spec, weight, bias, x, y):
    """Held-out probe score: R^2 for regression, accuracy for the classifiers."""
    if spec.task == "regression":
        pred = x @ weight + bias
        residual = float(((y - pred) ** 2).sum())
        total = float(((y - y.mean()) ** 2).sum())
        return float("nan") if total == 0 else 1.0 - residual / total
    if spec.task == "binary":
        return float(((x @ weight + bias > 0).astype(np.float64) == y).mean())
    return float((np.argmax(x @ weight.T + bias, axis=1) == y).mean())


def _baseline_score(spec, y_train, y_test):
    """What a probe that ignores the activations would score, the bar a probe must beat."""
    if spec.task == "regression":
        return 0.0                                   # R^2 of predicting the mean
    if spec.task == "binary":
        majority = 1.0 if y_train.mean() >= 0.5 else 0.0
        return float((y_test == majority).mean())
    counts = np.bincount(y_train.astype(np.int64), minlength=spec.n_classes)
    return float((y_test == counts.argmax()).mean())


def probe_direction(spec, weight):
    """The residual-stream direction an intervention pushes along, one vector per probe.

    A regression or binary probe has one weight vector and that is the direction. A
    multiclass probe has one vector per class and no single direction, so the max-tile
    probe uses the contrast that its declared hypothesis is about: the mean of the four
    corner classes minus the mean of the twelve non-corner classes, which is the direction
    that says "the max tile is in a corner".
    """
    if spec.task != "multiclass":
        return np.asarray(weight, dtype=np.float64)
    corners = np.asarray(CORNER_CELLS)
    others = np.setdiff1d(np.arange(spec.n_classes), corners)
    return weight[corners].mean(axis=0) - weight[others].mean(axis=0)


def _make_readout(net, declared):
    """Turn a declared readout name into a callable from net output to (B,) numpy.

    A TD net has no action logits, so a logit readout falls back to the value it does have.
    The fallback is reported rather than hidden, because it changes what the hypothesis
    means: for TD the claim becomes that the feature raises the afterstate value.
    """
    wants_logit = declared.startswith("logit:")
    if wants_logit and hooks.is_policy_net(net):
        action = int(declared.split(":")[1])

        def readout(out):
            logits = out[0].detach().float().cpu().numpy()
            others = np.delete(logits, action, axis=1).mean(axis=1)
            return logits[:, action] - others

        return readout, declared, False

    def value_readout(out):
        value = out[1] if isinstance(out, tuple) else out
        return value.detach().float().cpu().numpy()

    return value_readout, "value", wants_logit


def validate_probe(net, boards, layer, direction, spec, alpha_scale=1.0, device=None,
                   readout=None):
    """Push the residual stream along a probe direction and see if the decision follows.

    The direction is normalized and added at every cell of the layer, once with +alpha and
    once with -alpha, and the readout difference is taken per board so each board is its
    own control. The effect is signed by the hypothesis, so a positive effect means the
    network moved the way the feature says it should. The probe counts only if the
    bootstrap CI excludes zero.

    readout overrides the spec's declared readout, which is how one axis-level probe
    direction is read against each of its axis's two logits in turn.
    """
    device = device or hooks.net_device(net)
    norm = np.linalg.norm(direction)
    if norm == 0:
        raise ValueError(f"probe {spec.name} at layer {layer} has a zero direction")
    unit = direction / norm

    residuals = hooks.capture_residuals(net, boards, device=device)[layer]
    alpha = alpha_scale * float(residuals.norm(dim=-1).mean())
    step = torch.from_numpy(unit).float().to(device) * alpha

    read, readout_name, fell_back = _make_readout(net, readout or spec.readout)
    plus = read(hooks.run_with_interventions(net, boards, deltas={layer: (None, step)},
                                             device=device))
    minus = read(hooks.run_with_interventions(net, boards, deltas={layer: (None, -step)},
                                              device=device))
    effect_per_board = spec.predicted_sign * (plus - minus)
    effect, lo, hi = bootstrap_ci_mean(effect_per_board)
    return {
        "effect": effect,
        "effect_ci95": [lo, hi],
        "validated": bool(ci_excludes_zero(lo, hi)),
        "direction_as_predicted": bool(effect > 0),
        "alpha": alpha,
        "readout": readout_name,
        "readout_fell_back_to_value": bool(fell_back),
        "hypothesis": spec.hypothesis,
    }


def run_probes(net, boards, specs=None, layers=None, pooled=True, train_frac=0.7,
               seed=0, alpha_scale=1.0, device=None, validate=True):
    """Train and causally validate every declared probe at every layer.

    Returns a flat list of records, one per (feature, layer), each holding the held-out
    probe score, the baseline a feature-blind predictor would get, and the causal
    validation with its CI. Records are the whole result, including the failures: use
    negative_results to read off the probes that decoded but did not move the decision.

    A spec that declares secondary readouts also gets a causal_secondary list, which is the
    same probe direction read against the feature's other declared decisions.
    """
    specs = specs or PROBE_SPECS
    device = device or hooks.net_device(net)
    boards = np.ascontiguousarray(boards)
    activations = layer_activations(net, boards, pooled=pooled, device=device)
    if layers is None:
        layers = range(len(activations))
    train_idx, test_idx = _split(boards.shape[0], train_frac, seed)

    records = []
    for spec in specs:
        targets = spec.target(boards)
        for layer in layers:
            x = activations[layer]
            if not pooled:
                x = x.reshape(x.shape[0], -1)
            x_train, x_test = x[train_idx].astype(np.float64), x[test_idx].astype(np.float64)
            y_train, y_test = targets[train_idx], targets[test_idx]

            if spec.task == "regression":
                weight, bias = _fit_ridge(x_train, y_train)
            else:
                weight, bias = _fit_logistic(x_train, y_train, spec.n_classes, seed)

            record = {
                "feature": spec.name,
                "layer": int(layer),
                "task": spec.task,
                "metric": "r2" if spec.task == "regression" else "accuracy",
                "pooled": bool(pooled),
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "train_score": _score(spec, weight, bias, x_train, y_train),
                "test_score": _score(spec, weight, bias, x_test, y_test),
                "baseline_score": _baseline_score(spec, y_train, y_test),
            }
            if validate:
                direction = probe_direction(spec, weight)
                record["causal"] = validate_probe(net, boards, layer, direction, spec,
                                                  alpha_scale=alpha_scale, device=device)
                # A value net has no logits, so every logit readout of a spec collapses onto
                # the same value readout the primary already used. Reading it a second time
                # would report one measurement as two, so those are skipped rather than
                # duplicated.
                record["causal_secondary"] = [
                    validate_probe(net, boards, layer, direction, spec, readout=name,
                                   alpha_scale=alpha_scale, device=device)
                    for name in spec.secondary_readouts
                    if hooks.is_policy_net(net) or not name.startswith("logit:")
                ]
            records.append(record)
    return records


def negative_results(records):
    """The probes whose causal validation failed, which the write-up has to report.

    A probe that decodes well and moves nothing is the most interesting failure mode in
    H2, so it gets a function of its own rather than a filter someone might forget.
    """
    return [r for r in records
            if "causal" in r and not (r["causal"]["validated"] and r["causal"]["direction_as_predicted"])]
