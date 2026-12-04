"""H1: is the learned computation D4-equivariant, and where in the trunk does that happen?

2048 does not care which way up the board is. Rotate or reflect a position, relabel the
moves by the matching action permutation, and the game is the same game (rl2048.symmetry
proves that identity against the environment). Nothing in the architecture or the training
imposes that symmetry: the trunk has learned position embeddings, and neither agent uses
symmetry data augmentation, precisely so this question stays open. So the question is
whether the network learned it anyway.

For a policy the requirement is equivariance, policy(g s) = g applied to policy(s), and
the metric is mean KL(policy(g s) || g policy(s)) over a fixed board suite, per group
element. Both distributions are masked to the legal moves, which is sound only because
legality is itself equivariant; that is asserted on every call rather than assumed.

For an afterstate value function the requirement is invariance, V(g s) = V(s), since a
scalar has no direction to rotate. The metrics are the Spearman correlation of values
under g and the agreement of the greedy one-ply decision, which must land on the permuted
action.

Sanity anchors. A metric that reports low equivariance error on everything, or high error
on everything, would look like a finding either way, so this module carries two reference
policies with known answers, and the tests hold the metric to both. The empty-cell
references are exactly equivariant by construction (the number of empty cells in an
afterstate cannot depend on how the board is oriented), so they must score zero error and
perfect agreement. The always-up and row-index references are deliberately
frame-dependent, so they must score clearly nonzero error. A metric that fails either
direction is broken, and no number it produces about a trained network would mean
anything.

Causal follow-up and an architectural caveat that shapes it. Patching the residual stream
of the s run into the g s run, cell-aligned by the transform, localizes where the frame
matters. But note what this trunk is: after the input embedding, the blocks are
permutation-equivariant over the sixteen cell tokens and the readout is a mean-pool, so it
is permutation-invariant. Transplanting a whole aligned layer therefore reproduces the s
run's output exactly, at any layer, and the whole-layer recovered fraction is the same
number for every layer (the tests assert this rather than leaving it as a claim). All the
frame dependence enters at the position embeddings, so the informative experiment patches
a subset of cells, which is why every function here takes a positions argument.
"""

import numpy as np

from .. import env
from .. import paths
from .. import symmetry
from . import hooks
from .stats import bootstrap_ci_mean, spearman

# Slack allowed when deciding whether two action scores are tied. Reference policies score
# in whole numbers of empty cells and tie constantly; a strict argmax breaks those ties by
# action index, which is not an equivariant rule and would show up as a fake asymmetry.
TIE_TOLERANCE = 1e-6


def masked_log_softmax(logits, legal):
    """Log-probabilities over the legal actions only, illegal entries set to a flat zero.

    The zero is a placeholder, never a probability: the corresponding probability is
    exactly zero, so every consumer here multiplies these entries away. Keeping them
    finite avoids inf minus inf turning into nan inside the KL.
    """
    logits = np.asarray(logits, dtype=np.float64)
    if not legal.any(axis=1).all():
        raise ValueError("a board with no legal move has no masked policy distribution")
    shifted = np.where(legal, logits, -np.inf)
    peak = shifted.max(axis=1, keepdims=True)
    weights = np.exp(np.where(legal, shifted - peak, -np.inf))
    return np.where(legal, shifted - peak - np.log(weights.sum(axis=1, keepdims=True)), 0.0)


def masked_probs(logits, legal):
    """Probabilities over the legal actions, exactly zero on the illegal ones."""
    return np.where(legal, np.exp(masked_log_softmax(logits, legal)), 0.0)


def _assert_legality_is_equivariant(legal, legal_g, element):
    expected = symmetry.permute_action_logits(legal, element)
    if not np.array_equal(legal_g, expected):
        raise AssertionError(
            f"{element.name}: the legal mask of g(s) is not g applied to the mask of s, "
            "so the two policy distributions do not share a support"
        )


def _decision_agreement(scores_g, legal_g, expected_actions):
    """How often the transformed board's greedy choice is the permuted original choice.

    Returns (strict, tie_tolerant). Strict compares argmax to argmax and inherits the
    fixed tie-break by action index, which is not equivariant, so it undercounts on any
    scoring rule that ties. Tie tolerant asks the honest question instead: is the permuted
    action still optimal on the transformed board.
    """
    masked = np.where(legal_g, scores_g, -np.inf)
    strict = float((masked.argmax(axis=1) == expected_actions).mean())
    chosen = np.take_along_axis(masked, expected_actions[:, None], axis=1)[:, 0]
    tolerant = float((chosen >= masked.max(axis=1) - TIE_TOLERANCE).mean())
    return strict, tolerant


def policy_equivariance(logit_fn, boards, elements=None, with_ci=True):
    """H1 for a policy: mean KL(policy(g s) || g policy(s)) per group element.

    logit_fn maps (B, 4, 4) boards to (B, 4) unmasked logits, which is what
    hooks.make_logit_fn returns for a PolicyValueNet and what the reference policies below
    provide. Returns one record per element with the mean KL and its bootstrap CI, the
    median KL, and decision agreement. The identity element is included as a free check:
    its KL is zero by construction and any drift there means the plumbing is wrong.
    """
    elements = elements or symmetry.D4_ELEMENTS
    boards = np.ascontiguousarray(boards)
    legal = env.legal_moves(boards)
    logits = logit_fn(boards)
    log_probs = masked_log_softmax(logits, legal)
    best = np.where(legal, logits, -np.inf).argmax(axis=1)

    records = []
    for element in elements:
        boards_g = element.transform(boards)
        legal_g = env.legal_moves(boards_g)
        _assert_legality_is_equivariant(legal, legal_g, element)

        logits_g = logit_fn(boards_g)
        log_p = masked_log_softmax(logits_g, legal_g)          # policy(g s)
        probs_p = np.where(legal_g, np.exp(log_p), 0.0)
        log_q = symmetry.permute_action_logits(log_probs, element)  # g applied to policy(s)

        kl = np.where(legal_g, probs_p * (log_p - log_q), 0.0).sum(axis=1)
        strict, tolerant = _decision_agreement(
            logits_g, legal_g, symmetry.permute_actions(best, element))

        record = {
            "element": element.name,
            "n_boards": int(boards.shape[0]),
            "mean_kl": float(kl.mean()),
            "median_kl": float(np.median(kl)),
            "max_kl": float(kl.max()),
            "decision_agreement": strict,
            "decision_agreement_tie_tolerant": tolerant,
        }
        if with_ci:
            _, lo, hi = bootstrap_ci_mean(kl)
            record["mean_kl_ci95"] = [lo, hi]
        records.append(record)
    return records


def value_equivariance(value_fn, boards, elements=None, reward_scale=128.0, gamma=1.0):
    """H1 for an afterstate value function: is V invariant and does the decision follow g?

    value_fn maps (B, 4, 4) boards to (B,) values, which is what hooks.make_value_fn
    returns for a ValueNet. Reports the Spearman correlation between V(s) and V(g s) over
    the suite, the mean absolute value gap, and how often the greedy one-ply decision on
    g s is the permuted greedy decision on s, using the same reward scale and gamma the
    run trained with so the decision rule matches the eval policy exactly.
    """
    elements = elements or symmetry.D4_ELEMENTS
    boards = np.ascontiguousarray(boards)
    values = value_fn(boards)
    legal = env.legal_moves(boards)
    q, _ = hooks.td_action_values(value_fn, boards, reward_scale=reward_scale, gamma=gamma)
    best = np.where(legal, q, -np.inf).argmax(axis=1)

    records = []
    for element in elements:
        boards_g = element.transform(boards)
        legal_g = env.legal_moves(boards_g)
        _assert_legality_is_equivariant(legal, legal_g, element)

        values_g = value_fn(boards_g)
        q_g, _ = hooks.td_action_values(value_fn, boards_g, reward_scale=reward_scale, gamma=gamma)
        strict, tolerant = _decision_agreement(
            q_g, legal_g, symmetry.permute_actions(best, element))

        diff = np.abs(values_g - values)
        _, lo, hi = bootstrap_ci_mean(diff)
        records.append({
            "element": element.name,
            "n_boards": int(boards.shape[0]),
            "value_spearman": spearman(values, values_g),
            "mean_abs_value_diff": float(diff.mean()),
            "mean_abs_value_diff_ci95": [lo, hi],
            "decision_agreement": strict,
            "decision_agreement_tie_tolerant": tolerant,
        })
    return records


def net_equivariance(net, boards, device=None, elements=None, reward_scale=None, gamma=None):
    """Run whichever H1 metric fits the net: the policy KL for PPO, invariance for TD."""
    device = device or hooks.net_device(net)
    if hooks.is_policy_net(net):
        return policy_equivariance(hooks.make_logit_fn(net, device=device), boards,
                                   elements=elements)
    return value_equivariance(hooks.make_value_fn(net, device=device), boards,
                              elements=elements,
                              reward_scale=128.0 if reward_scale is None else reward_scale,
                              gamma=1.0 if gamma is None else gamma)


def equivariance_across_checkpoints(checkpoint_paths, boards, device=None, elements=None,
                                    runs_dir=None):
    """H1 over a run's saved checkpoints, tidied for plotting against env_steps.

    Returns a flat list of records, one per (checkpoint, group element), each carrying
    env_steps, algo and seed alongside the metric fields, so a caller can group by element
    and plot KL or agreement against training progress with no further reshaping. The
    reward scale and gamma of a TD run are read from its own saved config, so the decision
    rule always matches how that run acted.

    Checkpoints are recorded against `runs_dir` (`td_seed1/ckpt_000050000384.pt`) so the
    records do not depend on where the run directories live.
    """
    records = []
    for path in checkpoint_paths:
        net, state = hooks.load_net_from_checkpoint(path, device=device)
        config = state["config"]
        metrics = net_equivariance(
            net, boards, device=device, elements=elements,
            reward_scale=config.get("reward_scale"), gamma=config.get("gamma"))
        for metric in metrics:
            records.append({
                "checkpoint": paths.record(path, base=runs_dir),
                "algo": state["algo"],
                "seed": int(state["seed"]),
                "env_steps": int(state["env_steps"]),
                **metric,
            })
    return records


def _policy_error(logits_g, legal_g, log_q):
    """Per-board KL(policy(g s) || g policy(s)) given already-masked pieces."""
    log_p = masked_log_softmax(logits_g, legal_g)
    probs_p = np.where(legal_g, np.exp(log_p), 0.0)
    return np.where(legal_g, probs_p * (log_p - log_q), 0.0).sum(axis=1)


def patch_equivariance_by_layer(net, boards, element, positions=None, device=None):
    """Localize the equivariance error by transplanting the s run into the g s run.

    For each layer, the residual stream of the run on s is cell-aligned by the transform
    (cell p of s sits where the transform sends it) and written into the run on g s at the
    chosen positions. The equivariance error is then recomputed, and the recovered
    fraction is how much of the unpatched error the transplant removed: 1.0 means the
    patch fully restored equivariance, 0.0 means it changed nothing, and a negative value
    means it made the network less equivariant, which is a real possible outcome and is
    reported as such.

    positions selects which of the sixteen cells to patch, defaulting to all of them.
    Read the module docstring before interpreting the default: with every cell patched the
    result is architecturally forced to be identical at every layer, so a whole-layer sweep
    is a control, and the localization lives in per-cell or per-subset sweeps.

    The error is the H1 KL for a policy net, and the absolute value gap |V(g s) - V(s)| for
    a value net.
    """
    device = device or hooks.net_device(net)
    boards = np.ascontiguousarray(boards)
    boards_g = element.transform(boards)
    legal = env.legal_moves(boards)
    legal_g = env.legal_moves(boards_g)
    _assert_legality_is_equivariant(legal, legal_g, element)

    policy_net = hooks.is_policy_net(net)
    residuals = hooks.capture_residuals(net, boards, device=device)
    aligned = [symmetry.permute_cells(r, element) for r in residuals]
    position_list = list(range(net.trunk.config.n_positions)) if positions is None else list(positions)

    if policy_net:
        logit_fn = hooks.make_logit_fn(net, device=device)
        log_q = symmetry.permute_action_logits(masked_log_softmax(logit_fn(boards), legal), element)
        baseline = _policy_error(logit_fn(boards_g), legal_g, log_q)
    else:
        value_fn = hooks.make_value_fn(net, device=device)
        values = value_fn(boards)
        baseline = np.abs(value_fn(boards_g) - values)

    layers = []
    for layer in range(net.trunk.config.n_layers):
        patches = {layer: (position_list, aligned[layer][:, position_list, :])}
        out = hooks.run_with_interventions(net, boards_g, patches=patches, device=device)
        if policy_net:
            logits = (out[0] if isinstance(out, tuple) else out).detach().float().cpu().numpy()
            error = _policy_error(logits, legal_g, log_q)
        else:
            patched_values = (out[1] if isinstance(out, tuple) else out).detach().float().cpu().numpy()
            error = np.abs(patched_values - values)
        mean_error = float(error.mean())
        base_mean = float(baseline.mean())
        recovered = (base_mean - mean_error) / base_mean if base_mean > 0 else float("nan")
        layers.append({
            "layer": layer,
            "error_after_patch": mean_error,
            "recovered_fraction": float(recovered),
        })

    return {
        "element": element.name,
        "metric": "kl" if policy_net else "abs_value_diff",
        "positions": position_list,
        "n_boards": int(boards.shape[0]),
        "baseline_error": float(baseline.mean()),
        "layers": layers,
    }


def empty_cell_reference_logits(boards):
    """Score each action by the empty cells in its afterstate. Exactly D4-equivariant.

    This is the sanity anchor the equivariance metric has to return zero on. The argument
    is airtight and needs no network: the afterstate of the transformed board under the
    permuted action is the transform of the afterstate (rl2048.symmetry proves that
    against the env), and rotating a board does not create or destroy empty cells, so the
    scores permute exactly with the actions.
    """
    boards = np.ascontiguousarray(boards)
    n = boards.shape[0]
    scores = np.zeros((n, 4), dtype=np.float64)
    for a in range(4):
        after, _, _ = env.move(boards, a)
        scores[:, a] = (after.reshape(n, 16) == 0).sum(axis=1)
    return scores


def always_up_reference_logits(boards, strength=2.0):
    """A policy that always leans up, whatever the board says. Deliberately not equivariant.

    The anchor in the other direction: a metric that cannot see this is not measuring
    anything. Note the exact stabilizer, because it is a feature and not a failure. This
    policy is invariant under the two elements whose permutation fixes "up", namely the
    identity and the left-right mirror, so those two must still score zero, and the other
    six must score clearly above it.
    """
    logits = np.zeros((boards.shape[0], 4), dtype=np.float64)
    logits[:, env.UP] = strength
    return logits


def empty_cell_reference_values(boards):
    """V = number of empty cells. Exactly D4-invariant, the value-side anchor."""
    boards = np.ascontiguousarray(boards)
    return (boards.reshape(boards.shape[0], 16) == 0).sum(axis=1).astype(np.float64)


def row_index_reference_values(boards):
    """V = sum of tile exponent times row index. Frame-dependent by construction.

    The value-side anchor in the failing direction: it prefers mass low on the board, so
    any element that moves rows around must break its invariance. Its stabilizer is the
    identity and the left-right mirror, which leave every row where it was.
    """
    boards = np.ascontiguousarray(boards).astype(np.float64)
    rows = np.arange(4, dtype=np.float64).reshape(1, 4, 1)
    return (boards * rows).sum(axis=(1, 2))


# The elements that fix "up" and leave every row where it was. The two deliberately
# non-equivariant references above are equivariant under exactly these, so a test that
# demands nonzero error must skip them.
NON_EQUIVARIANT_REFERENCE_STABILIZER = ("identity", "flip_horizontal")
