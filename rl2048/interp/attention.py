"""Stage 2: what the causally significant heads attend to, and interventions on the pattern.

Stage 1 established by ablation which attention heads play strength depends on and stopped
there. The pre-registration licenses attention-pattern narratives for exactly those heads.
A pattern read off a network is descriptive, so this module does two things rather than
one: it summarizes the patterns quantitatively over a board suite, and it supplies the
interventions that turn a description into a causal claim, by replacing a head's attention
distribution while leaving that head's value vectors alone and replaying the games.

The trunk computes attention with F.scaled_dot_product_attention, which does not hand back
the probabilities, so they are recomputed here from the same q and k the block used,
captured by a forward hook on the block's qkv projection. That the recomputation is exact
is checked rather than assumed: reconstruction_error compares pattern @ v against the
per-head attention output the trunk itself reports, and the tests hold it to float
tolerance. Nothing here modifies rl2048.model.

Pattern interventions replace a head's attention distribution with a declared one and
recompute that head's output from the board's own value vectors. Three modes carry the
stage 2 questions. "mean" freezes the pattern at its suite average, which removes the
pattern's dependence on the board while leaving the learned positional routing intact.
"uniform" removes the routing as well, leaving the head reading an unweighted average of
every cell. "self" replaces attention with the identity, so each cell reads only itself.
Comparing those against mean-ablating the whole head separates what the head routes from
what it moves: mean-ablation replaces the head's output, a pattern intervention leaves the
output content-dependent and only changes where it is read from.

The structural summaries below are all of the form "how much of a head's attention mass
lands on a declared set of cells, against what an unweighted pattern would put there". The
declared sets are the ones a 2048 story would need: the query cell itself, its row, its
column, its orthogonal neighbours, the neighbours it could merge with, the max-tile cell,
the empty cells, and the three D4 orbits of the board (corners, edges, centre). The
enrichment is a ratio of means over boards with a percentile bootstrap CI, so a head that
attends to a set no more than an unweighted pattern would returns an interval containing 1.
"""

import contextlib
import math

import numpy as np
import torch
import torch.nn.functional as F

from . import hooks
from .stats import bootstrap_ci_mean, bootstrap_ci_ratio_of_means

# The three orbits of the sixteen cells under D4, the same partition H1 localized over.
CORNERS = (0, 3, 12, 15)
EDGES = (1, 2, 4, 7, 8, 11, 13, 14)
CENTER = (5, 6, 9, 10)

# Attention distributions a head can be forced to use. "actual" recomputes the head's own
# pattern and is the plumbing control: it must reproduce the unintervened forward exactly.
PATTERN_MODES = ("actual", "mean", "uniform", "self", "row", "col")

ROW_OF = np.arange(16) // 4
COL_OF = np.arange(16) % 4


def _split_qkv(qkv, n_heads, head_dim):
    """(B, 16, 3*d) from a block's qkv projection -> q, k, v each (B, n_heads, 16, head_dim).

    The reshape and permute are copied from TransformerBlock.forward, so the head that this
    module calls h is the head the trunk calls h and the one head_ablation ablates.
    """
    b, t, _ = qkv.shape
    reshaped = qkv.reshape(b, t, 3, n_heads, head_dim).permute(2, 0, 3, 1, 4)
    return reshaped[0], reshaped[1], reshaped[2]


@contextlib.contextmanager
def _qkv_capture(net, store):
    """Stash every block's qkv output for the duration of the block, then detach the hooks."""
    trunk = hooks.trunk_of(net)
    handles = []
    try:
        for layer, block in enumerate(trunk.blocks):
            handles.append(block.qkv.register_forward_hook(
                lambda module, args, output, layer=layer: store.__setitem__(layer, output)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def _patterns_from_qkv(qkv, n_heads, head_dim):
    q, k, _ = _split_qkv(qkv, n_heads, head_dim)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
    return torch.softmax(scores, dim=-1)


def attention_patterns(net, boards, device=None, batch_size=512):
    """Attention probabilities of every head, as (n_layers, B, n_heads, 16, 16) float32 numpy.

    Entry [layer, board, head, q, k] is how much of query cell q's attention head h puts on
    key cell k, which sums to one over k.
    """
    device = device or hooks.net_device(net)
    trunk = hooks.trunk_of(net)
    n_heads = trunk.config.n_heads
    head_dim = trunk.config.d_model // n_heads
    chunks = []
    for start in range(0, boards.shape[0], batch_size):
        tokens = hooks.board_tokens(boards[start:start + batch_size], device)
        store = {}
        with _qkv_capture(net, store):
            with torch.no_grad():
                net(tokens)
        chunks.append(torch.stack([_patterns_from_qkv(store[layer], n_heads, head_dim)
                                   for layer in range(len(trunk.blocks))]).float().cpu())
    return torch.cat(chunks, dim=1).numpy()


def reconstruction_error(net, boards, device=None):
    """Largest absolute gap between pattern @ v and the trunk's own per-head attention output.

    The patterns above are recomputed rather than read out, so this is the check that the
    recomputation is the same operation the network performed. Every pattern-based number in
    stage 2 rests on it.
    """
    device = device or hooks.net_device(net)
    trunk = hooks.trunk_of(net)
    n_heads = trunk.config.n_heads
    head_dim = trunk.config.d_model // n_heads
    tokens = hooks.board_tokens(boards, device)
    store = {}
    with _qkv_capture(net, store):
        with torch.no_grad():
            intermediates = net(tokens, return_intermediates=True)[-1]
    worst = 0.0
    for layer in range(len(trunk.blocks)):
        _, _, v = _split_qkv(store[layer], n_heads, head_dim)
        pattern = _patterns_from_qkv(store[layer], n_heads, head_dim)
        rebuilt = torch.matmul(pattern, v)
        reported = intermediates["attention_per_head"][layer]
        worst = max(worst, float((rebuilt - reported).abs().max()))
    return worst


def structural_masks(boards):
    """Declared cell sets per board and query, as {name: (B, 16, 16) bool over [board, q, k]}.

    Every set is computed from the board by the same rules the game uses, never from the
    network. Sets that do not depend on the query are broadcast across it.
    """
    boards = np.ascontiguousarray(boards)
    n = boards.shape[0]
    flat = boards.reshape(n, 16)

    same_row = (ROW_OF[:, None] == ROW_OF[None, :])
    same_col = (COL_OF[:, None] == COL_OF[None, :])
    diagonal = np.eye(16, dtype=bool)
    neighbour = (np.abs(ROW_OF[:, None] - ROW_OF[None, :])
                 + np.abs(COL_OF[:, None] - COL_OF[None, :])) == 1

    equal_values = (flat[:, :, None] == flat[:, None, :]) & (flat[:, :, None] != 0)
    merge_partner = equal_values & neighbour[None]
    in_mergeable_pair = merge_partner.any(axis=1)                      # (B, 16) over keys
    max_cell = np.zeros((n, 16), dtype=bool)
    max_cell[np.arange(n), flat.argmax(axis=1)] = True

    def per_key(mask_over_keys):
        """(B, 16) over keys -> (B, 16, 16) with the same set for every query."""
        return np.repeat(mask_over_keys[:, None, :], 16, axis=1)

    def fixed(cells):
        mask = np.zeros(16, dtype=bool)
        mask[list(cells)] = True
        return np.broadcast_to(mask[None, None, :], (n, 16, 16))

    return {
        "self": np.broadcast_to(diagonal[None], (n, 16, 16)),
        "same_row_excluding_self": np.broadcast_to((same_row & ~diagonal)[None], (n, 16, 16)),
        "same_col_excluding_self": np.broadcast_to((same_col & ~diagonal)[None], (n, 16, 16)),
        "orthogonal_neighbour": np.broadcast_to(neighbour[None], (n, 16, 16)),
        "merge_partner_of_query": merge_partner,
        "cell_in_a_mergeable_pair": per_key(in_mergeable_pair),
        "max_tile_cell": per_key(max_cell),
        "empty_cell": per_key(flat == 0),
        "occupied_cell": per_key(flat != 0),
        "corner_cell": fixed(CORNERS),
        "edge_cell": fixed(EDGES),
        "center_cell": fixed(CENTER),
    }


def _enrichment(pattern, mask):
    """Attention mass on a declared set against what an unweighted pattern would put there.

    pattern is (B, 16, 16) for one head and mask is the same shape. A query is skipped when
    its set is empty or is the whole board, since the ratio is then undefined or forced to
    one. Returns per-board sums of the observed and the unweighted mass, ready to be
    bootstrapped together as a ratio of means, and the count of queries that contributed.
    """
    size = mask.sum(axis=2).astype(np.float64)                  # (B, 16)
    usable = (size >= 1) & (size <= 15)
    counts = usable.sum(axis=1)
    keep = counts > 0
    scale = np.maximum(counts, 1)
    observed = np.where(usable, (pattern * mask).sum(axis=2), 0.0).sum(axis=1) / scale
    expected = np.where(usable, size / 16.0, 0.0).sum(axis=1) / scale
    return observed[keep], expected[keep], int(keep.sum())


def _pairwise_total_variation(pattern):
    """Mean total-variation distance between the 16 query rows of each board's pattern.

    Zero means every cell receives the same attention distribution, so the head is reading
    one board summary rather than routing per query.
    """
    diff = np.abs(pattern[:, :, None, :] - pattern[:, None, :, :]).sum(axis=3) * 0.5
    upper = np.triu_indices(16, k=1)
    return diff[:, upper[0], upper[1]].mean(axis=1)


def head_pattern_summary(patterns, boards, layer, head):
    """Quantitative description of one head's attention over a board suite.

    patterns is the array attention_patterns returns. Every number is a mean over the suite
    with a percentile bootstrap CI over boards, n being the number of boards. This is
    descriptive by construction: it says where a head looks, not that looking there matters.
    """
    pattern = patterns[layer, :, head].astype(np.float64)       # (B, 16, 16)
    n_boards = pattern.shape[0]

    entropy = -(pattern * np.log(np.clip(pattern, 1e-12, None))).sum(axis=2).mean(axis=1)
    top_mass = pattern.max(axis=2).mean(axis=1)
    query_spread = _pairwise_total_variation(pattern)
    suite_mean = pattern.mean(axis=0)
    board_spread = (np.abs(pattern - suite_mean[None]).sum(axis=2) * 0.5).mean(axis=1)

    def with_ci(values):
        mean, lo, hi = bootstrap_ci_mean(values)
        return {"mean": mean, "ci95": [lo, hi]}

    sets = {}
    for name, mask in structural_masks(boards).items():
        observed, expected, used = _enrichment(pattern, mask)
        if used == 0:
            continue
        ratio, lo, hi = bootstrap_ci_ratio_of_means(observed, expected)
        sets[name] = {
            "enrichment": ratio,
            "enrichment_ci95": [lo, hi],
            "enriched": bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 1.0 or hi < 1.0)),
            "mean_mass_per_query": float(observed.mean()),
            "mean_unweighted_mass_per_query": float(expected.mean()),
            "n_boards_used": used,
        }

    key_mass = suite_mean.mean(axis=0)
    return {
        "layer": int(layer),
        "head": int(head),
        "n_boards": int(n_boards),
        "entropy_nats": with_ci(entropy),
        "effective_keys_attended": float(np.exp(entropy.mean())),
        "max_attention_per_query": with_ci(top_mass),
        "query_dependence_tv": with_ci(query_spread),
        "board_dependence_tv": with_ci(board_spread),
        "mean_key_mass": [float(x) for x in key_mass],
        "top_key_cells": [int(c) for c in np.argsort(key_mass)[::-1][:4]],
        "suite_mean_pattern": suite_mean.tolist(),
        "sets": sets,
    }


def pattern_means(net, boards, device=None, batch_size=512):
    """Suite-mean attention pattern of every head, as a (n_layers, n_heads, 16, 16) tensor.

    This is the reference an intervention freezes a head's pattern at. It is a mean of
    row-stochastic matrices, so it is row-stochastic itself and needs no renormalization.
    """
    patterns = attention_patterns(net, boards, device=device, batch_size=batch_size)
    return torch.from_numpy(patterns.mean(axis=1)).float()


def _fixed_pattern(mode, size, device, dtype):
    if mode == "uniform":
        return torch.full((size, size), 1.0 / size, device=device, dtype=dtype)
    if mode == "self":
        return torch.eye(size, device=device, dtype=dtype)
    lines = ROW_OF if mode == "row" else COL_OF
    same = torch.from_numpy((lines[:, None] == lines[None, :]).astype(np.float32))
    return (same / same.sum(dim=1, keepdim=True)).to(device=device, dtype=dtype)


def _pattern_pre_hook(block, layer, entries, means, store):
    """Pre-hook on a block's output projection that rewrites chosen heads' attention.

    The hook sees the concatenated per-head attention output, exactly as the head-ablation
    hook does, and replaces the channels of each named head with pattern @ v computed from
    the block's own value vectors. Every other head is left as the block computed it.
    """
    n_heads = block.n_heads
    head_dim = block.head_dim

    def hook(module, args):
        merged = args[0].clone()
        q, k, v = _split_qkv(store[layer], n_heads, head_dim)
        for head, mode in entries:
            if mode == "actual":
                scores = torch.matmul(q[:, head], k[:, head].transpose(-2, -1)) / math.sqrt(head_dim)
                pattern = torch.softmax(scores, dim=-1)
            elif mode == "mean":
                pattern = means[layer, head].to(device=merged.device, dtype=merged.dtype)
            else:
                pattern = _fixed_pattern(mode, merged.shape[1], merged.device, merged.dtype)
            out = torch.matmul(pattern.to(v.dtype), v[:, head])
            merged[:, :, head * head_dim:(head + 1) * head_dim] = out.to(merged.dtype)
        return (merged,)

    return hook


@contextlib.contextmanager
def pattern_interventions(net, specs, means=None):
    """Force chosen heads onto declared attention distributions for the duration of the block.

    specs is a sequence of (layer, head, mode) with mode from PATTERN_MODES. The head's
    value vectors are still computed from the board being evaluated, so this intervenes on
    where the head reads and not on what it reads, which is the distinction stage 1's
    mean-ablation cannot make.
    """
    specs = [(int(layer), int(head), str(mode)) for layer, head, mode in specs]
    for _, _, mode in specs:
        if mode not in PATTERN_MODES:
            raise ValueError(f"unknown pattern mode {mode!r}; expected one of {PATTERN_MODES}")
    if any(mode == "mean" for _, _, mode in specs) and means is None:
        raise ValueError("the 'mean' pattern mode needs the means from pattern_means")

    trunk = hooks.trunk_of(net)
    by_layer = {}
    for layer, head, mode in specs:
        by_layer.setdefault(layer, []).append((head, mode))

    store = {}
    handles = []
    try:
        for layer, entries in by_layer.items():
            block = trunk.blocks[layer]
            handles.append(block.qkv.register_forward_hook(
                lambda module, args, output, layer=layer: store.__setitem__(layer, output)))
            handles.append(block.proj.register_forward_pre_hook(
                _pattern_pre_hook(block, layer, entries, means, store)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def make_pattern_value_fn(net, specs, means=None, device=None):
    """A value function on (B, 4, 4) boards with the named heads' patterns replaced."""
    device = device or hooks.net_device(net)

    def value_fn(boards):
        tokens = hooks.board_tokens(boards, device)
        with pattern_interventions(net, specs, means=means):
            with torch.no_grad():
                out = net(tokens)
        value = out[1] if isinstance(out, tuple) else out
        return value.detach().float().cpu().numpy()

    return value_fn


def make_pattern_policy(net, specs, means=None, reward_scale=128.0, gamma=1.0, device=None):
    """The greedy one-ply eval policy of a net whose named heads use replaced patterns.

    Same signature and same decision rule as head_ablation.make_ablated_policy, so a
    pattern-intervened score and a head-ablated score come out of the same harness and
    differ only by the intervention.
    """
    value_fn = make_pattern_value_fn(net, specs, means=means, device=device)

    def policy(boards, rng=None):
        actions, _ = hooks.td_decision(value_fn, boards, reward_scale=reward_scale, gamma=gamma)
        return actions

    return policy
