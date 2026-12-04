"""Stage 2: path patching from an attention head to the value head, and a value lens by depth.

Stage 1 localized at residual-stream positions. That answers where a difference is carried
and not which route carries it, because a residual-stream position is read by every
downstream component at once. This module patches along paths instead: the change an
ablation would make to one head's contribution is delivered to exactly one downstream
receiver, every other consumer of the residual stream keeps its unablated input, and
everything downstream of the receiver is recomputed. The effect on the readout is then
attributable to that route.

How the delta is built. Mean-ablating head h of layer L replaces that head's channels of
the concatenated attention output with a per-position reference mean. The block's output
projection is linear, so the effect on the residual stream is
delta = (mean - actual) @ proj.weight.T, computed inside a pre-hook on that projection
without changing what the projection actually receives. Adding delta to a receiver's input
and nothing else is the path patch. Sending it to every receiver at once is not the same
thing as the ablation, because the true ablation also changes what the intervening
components emit, and those changes are read further downstream; the difference between the
sum of the single-path effects and the whole-head effect is exactly that higher-order term
and is reported rather than assumed away.

The receivers, named as strings so a result table reads without a legend:

    mlp{l}          the MLP sublayer of block l, patched at its pre-norm input
    attn{l}         the attention sublayer of block l, patched at its pre-norm input
    attn{l}_qk      the same, but only the query and key projections see the delta
    attn{l}_v       the same, but only the value projection sees it
    attn{l}h{j}     the same, restricted to head j of block l
    readout         the final layer norm, so the delta reaches the pooled vector and the
                    value head without passing through any component on the way
    all             not a path: the ordinary whole-head mean-ablation, kept as the control
                    that the path decomposition is measured against

The value lens runs the opposite way. Instead of asking how far down a head's influence
travels, it asks how early the answer is already there, by making every block after layer l
the identity so the trunk's own final layer norm, mean pool and value head read the residual
stream as it stood at layer l. That is not a trained probe and introduces no new parameters:
it is the network's own readout applied early. Because it produces a full value function it
also produces a policy, so "where is the value formed" can be answered in game score rather
than in value units.
"""

import contextlib
import re

import numpy as np
import torch
import torch.nn.functional as F

from . import hooks

_RECEIVER = re.compile(r"^(?:(?P<mlp>mlp)(?P<mlp_layer>\d+)"
                       r"|attn(?P<attn_layer>\d+)(?:h(?P<head>\d+))?(?:_(?P<part>qk|v))?"
                       r"|(?P<readout>readout)|(?P<all>all))$")


def parse_receiver(name):
    """Split a receiver name into its parts, raising on anything not in the declared grammar."""
    match = _RECEIVER.match(str(name))
    if not match:
        raise ValueError(f"unknown receiver {name!r}")
    if match.group("all"):
        return {"kind": "all"}
    if match.group("readout"):
        return {"kind": "readout"}
    if match.group("mlp"):
        return {"kind": "mlp", "layer": int(match.group("mlp_layer"))}
    return {"kind": "attn", "layer": int(match.group("attn_layer")),
            "head": None if match.group("head") is None else int(match.group("head")),
            "part": match.group("part")}


def receiver_names(n_layers, source_layer, splits=True):
    """Every receiver downstream of a head in `source_layer`, in computation order.

    The source head's own attention sublayer is not downstream of itself, so block
    `source_layer` contributes only its MLP. `readout` closes the list and is the route that
    reaches the value head without being read by anything.
    """
    names = [f"mlp{source_layer}"]
    for layer in range(source_layer + 1, n_layers):
        names.append(f"attn{layer}")
        if splits:
            names += [f"attn{layer}_qk", f"attn{layer}_v"]
        names.append(f"mlp{layer}")
    names.append("readout")
    return names


def _delta_pre_hook(head, mean, store, apply_here):
    """Pre-hook on a block's output projection: compute the ablation delta, optionally apply it.

    With apply_here false the projection receives exactly what it would have received, so the
    run is the clean run and the delta is only recorded for the receiver hooks to use.
    """

    def hook(module, args):
        merged = args[0]
        head_dim = mean.shape[-1]
        lo = head * head_dim
        hi = lo + head_dim
        reference = mean.to(device=merged.device, dtype=merged.dtype)
        delta_pre = torch.zeros_like(merged)
        delta_pre[:, :, lo:hi] = reference - merged[:, :, lo:hi]
        store["delta"] = F.linear(delta_pre, module.weight)
        if not apply_here:
            return None
        replaced = merged.clone()
        replaced[:, :, lo:hi] = reference
        return (replaced,)

    return hook


def _add_delta_pre_hook(store):
    def hook(module, args):
        return (args[0] + store["delta"],)

    return hook


def _attention_receiver_hooks(block, store, head, part):
    """Hooks that deliver the delta to one block's attention sublayer, optionally in part.

    The block computes q, k and v from one projection of one layer-normed input, so a
    delta that only the queries and keys should see cannot be delivered by perturbing that
    input alone. Both the clean and the perturbed projections are therefore evaluated and
    spliced: the perturbed one supplies the requested third of the channels (and the
    requested head's slice of it), the clean one supplies the rest.

    The perturbed pass is computed with the functional forms of the two modules rather than
    by calling them, because calling them from inside their own hooks would re-enter those
    hooks and never terminate. The parameters used are the modules' own, so the two paths
    compute the same function.
    """
    stash = {}

    def ln1_pre(module, args):
        stash["x"] = args[0]
        return None

    def qkv_forward(module, args, output):
        normed = F.layer_norm(stash["x"] + store["delta"], block.ln1.normalized_shape,
                              block.ln1.weight, block.ln1.bias, block.ln1.eps)
        perturbed = F.linear(normed, module.weight, module.bias)
        if part is None and head is None:
            return perturbed
        width = output.shape[-1] // 3
        head_dim = width // block.n_heads
        thirds = (0, 1) if part == "qk" else ((2,) if part == "v" else (0, 1, 2))
        mixed = output.clone()
        for third in thirds:
            base = third * width
            if head is None:
                mixed[..., base:base + width] = perturbed[..., base:base + width]
            else:
                lo = base + head * head_dim
                mixed[..., lo:lo + head_dim] = perturbed[..., lo:lo + head_dim]
        return mixed

    return ln1_pre, qkv_forward


@contextlib.contextmanager
def path_patch(net, layer, head, head_means, receivers):
    """Deliver a head's mean-ablation delta to the named receivers only.

    receivers is a sequence of receiver names. The special name "all" is the ordinary
    whole-head mean-ablation and may not be combined with a path, since it is the thing the
    paths are being measured against rather than one of them.
    """
    trunk = hooks.trunk_of(net)
    parsed = [parse_receiver(name) for name in receivers]
    if any(entry["kind"] == "all" for entry in parsed) and len(parsed) > 1:
        raise ValueError("'all' is the whole-head control, not a path to combine with others")
    apply_at_source = bool(parsed) and parsed[0]["kind"] == "all"

    mean = head_means[layer, head]
    store = {}
    handles = [trunk.blocks[layer].proj.register_forward_pre_hook(
        _delta_pre_hook(head, mean, store, apply_at_source))]
    try:
        for entry in parsed:
            if entry["kind"] == "all":
                continue
            if entry["kind"] == "readout":
                handles.append(trunk.ln_f.register_forward_pre_hook(_add_delta_pre_hook(store)))
            elif entry["kind"] == "mlp":
                if entry["layer"] < layer:
                    raise ValueError(f"mlp{entry['layer']} is not downstream of layer {layer}")
                handles.append(trunk.blocks[entry["layer"]].ln2.register_forward_pre_hook(
                    _add_delta_pre_hook(store)))
            else:
                if entry["layer"] <= layer:
                    raise ValueError(f"attn{entry['layer']} is not downstream of layer {layer}")
                block = trunk.blocks[entry["layer"]]
                if entry["part"] is None and entry["head"] is None:
                    handles.append(block.ln1.register_forward_pre_hook(_add_delta_pre_hook(store)))
                else:
                    ln1_pre, qkv_forward = _attention_receiver_hooks(
                        block, store, entry["head"], entry["part"])
                    handles.append(block.ln1.register_forward_pre_hook(ln1_pre))
                    handles.append(block.qkv.register_forward_hook(qkv_forward))
        yield
    finally:
        for handle in handles:
            handle.remove()


def make_path_value_fn(net, layer, head, head_means, receivers, device=None):
    """A value function on (B, 4, 4) boards under one path patch."""
    device = device or hooks.net_device(net)

    def value_fn(boards):
        tokens = hooks.board_tokens(boards, device)
        with path_patch(net, layer, head, head_means, receivers):
            with torch.no_grad():
                out = net(tokens)
        value = out[1] if isinstance(out, tuple) else out
        return value.detach().float().cpu().numpy()

    return value_fn


def make_path_policy(net, layer, head, head_means, receivers, reward_scale=128.0, gamma=1.0,
                     device=None):
    """The greedy one-ply eval policy of a net under one path patch.

    Identical decision rule to head_ablation.make_ablated_policy, so a path-patched score and
    an ablated score come out of the same harness.
    """
    value_fn = make_path_value_fn(net, layer, head, head_means, receivers, device=device)

    def policy(boards, rng=None):
        actions, _ = hooks.td_decision(value_fn, boards, reward_scale=reward_scale, gamma=gamma)
        return actions

    return policy


@contextlib.contextmanager
def truncate_after(net, layer):
    """Make every block after `layer` the identity, so the readout reads layer `layer`.

    layer = -1 leaves the embedding alone and skips every block, which is the lens on the
    token and position embeddings themselves. layer = n_layers - 1 attaches nothing and is
    the unmodified network.
    """
    trunk = hooks.trunk_of(net)
    handles = []
    try:
        for index in range(layer + 1, len(trunk.blocks)):
            handles.append(trunk.blocks[index].register_forward_hook(
                lambda module, args, output: (args[0], output[1])))
        yield
    finally:
        for handle in handles:
            handle.remove()


def make_lens_value_fn(net, layer, device=None):
    """The network's own value readout applied to the residual stream after `layer`."""
    device = device or hooks.net_device(net)

    def value_fn(boards):
        tokens = hooks.board_tokens(boards, device)
        with truncate_after(net, layer):
            with torch.no_grad():
                out = net(tokens)
        value = out[1] if isinstance(out, tuple) else out
        return value.detach().float().cpu().numpy()

    return value_fn


def make_lens_policy(net, layer, reward_scale=128.0, gamma=1.0, device=None):
    """The greedy one-ply policy of the value lens at `layer`, playable in the frozen harness."""
    value_fn = make_lens_value_fn(net, layer, device=device)

    def policy(boards, rng=None):
        actions, _ = hooks.td_decision(value_fn, boards, reward_scale=reward_scale, gamma=gamma)
        return actions

    return policy


def mlp_means(net, reference_boards, device=None, batch_size=512):
    """Per-position mean of every block's MLP contribution over a reference distribution.

    Returns (n_layers, 16, d_model). This is the MLP counterpart of
    hooks.compute_head_means, and it exists so an MLP sublayer can be removed on the same
    terms an attention head is: replaced by what it would emit on an average board rather
    than by zero.
    """
    device = device or hooks.net_device(net)
    trunk = hooks.trunk_of(net)
    total = None
    for start in range(0, reference_boards.shape[0], batch_size):
        tokens = hooks.board_tokens(reference_boards[start:start + batch_size], device)
        store = {}
        handles = [block.fc2.register_forward_hook(
            lambda module, args, output, layer=layer: store.__setitem__(layer, output))
            for layer, block in enumerate(trunk.blocks)]
        try:
            with torch.no_grad():
                net(tokens)
        finally:
            for handle in handles:
                handle.remove()
        summed = torch.stack([store[layer].sum(dim=0) for layer in range(len(trunk.blocks))])
        total = summed if total is None else total + summed
    return total / float(reference_boards.shape[0])


@contextlib.contextmanager
def mlp_ablations(net, layers, means):
    """Mean-ablate whole MLP sublayers, the same way a head is mean-ablated."""
    trunk = hooks.trunk_of(net)
    handles = []
    try:
        for layer in layers:
            handles.append(trunk.blocks[layer].fc2.register_forward_hook(
                lambda module, args, output, layer=layer:
                means[layer].to(device=output.device, dtype=output.dtype).expand_as(output)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def make_sublayer_ablated_policy(net, attn_layers=(), mlp_layers=(), head_means=None,
                                 mlp_reference=None, reward_scale=128.0, gamma=1.0, device=None):
    """The eval policy of a net with whole attention or MLP sublayers mean-ablated.

    An attention sublayer is removed by mean-ablating all of its heads, which is exactly the
    stage 1 intervention applied to a whole layer at once, so a sublayer result sits on the
    same scale as a head result.
    """
    device = device or hooks.net_device(net)
    ablations = [(layer, head) for layer in attn_layers
                 for head in range(hooks.trunk_of(net).config.n_heads)]

    def value_fn(boards):
        tokens = hooks.board_tokens(boards, device)
        with contextlib.ExitStack() as stack:
            if ablations:
                stack.enter_context(hooks.interventions(net, ablations=ablations,
                                                        head_means=head_means))
            if mlp_layers:
                stack.enter_context(mlp_ablations(net, list(mlp_layers), mlp_reference))
            with torch.no_grad():
                out = net(tokens)
        value = out[1] if isinstance(out, tuple) else out
        return value.detach().float().cpu().numpy()

    def policy(boards, rng=None):
        actions, _ = hooks.td_decision(value_fn, boards, reward_scale=reward_scale, gamma=gamma)
        return actions

    return policy


def cell_patch_propagation(net, boards, donor_boards, device=None):
    """How far a single-cell residual patch at each layer travels, and what it does to the value.

    For every layer and every cell, the cell's residual stream is overwritten with the same
    cell's residual from a donor board, and two quantities are measured. Locality is the
    share of the resulting change in the final residual stream that stays in the patched
    cell, which is one when nothing downstream mixes cells and falls as attention spreads
    the change. Readout gain is the change in the value output per unit of patch size, which
    says how directly a perturbation at that depth reaches the head.

    Both are properties of the architecture at this checkpoint rather than claims about what
    the network computes, and they are the quantities that decide whether a per-cell patching
    result at a late layer is evidence of computation there or of proximity to the readout.
    """
    device = device or hooks.net_device(net)
    trunk = hooks.trunk_of(net)
    n_layers = trunk.config.n_layers
    n_positions = trunk.config.n_positions

    clean_residuals = hooks.capture_residuals(net, boards, device=device)
    donor_residuals = hooks.capture_residuals(net, donor_boards, device=device)
    outputs, intermediates = hooks.forward_with_intermediates(net, boards, device=device)
    clean_final = intermediates["residual_streams"][-1]
    clean_value = (outputs[1] if isinstance(outputs, tuple) else outputs).detach().float()

    records = []
    for layer in range(n_layers):
        for position in range(n_positions):
            patch = donor_residuals[layer][:, [position], :]
            size = (patch - clean_residuals[layer][:, [position], :]).norm(dim=-1)[:, 0]
            with hooks.interventions(net, patches={layer: ([position], patch)}):
                out, patched = hooks.forward_with_intermediates(net, boards, device=device)
            value = (out[1] if isinstance(out, tuple) else out).detach().float()
            change = (patched["residual_streams"][-1] - clean_final).norm(dim=-1)  # (B, 16)
            total = change.sum(dim=1)
            keep = total > 0
            locality = torch.where(keep, change[:, position] / torch.clamp(total, min=1e-12),
                                   torch.zeros_like(total))
            gain = (value - clean_value).abs() / torch.clamp(size, min=1e-12)
            records.append({
                "layer": int(layer),
                "position": int(position),
                "locality": locality.float().cpu().numpy(),
                "readout_gain": gain.float().cpu().numpy(),
                "patch_size": size.float().cpu().numpy(),
            })
    return records


def sublayer_write_norms(net, boards, device=None):
    """How much each sublayer writes into the residual stream, per layer.

    Returns one record per layer holding the mean L2 norm per cell of the attention
    sublayer's write, of the MLP sublayer's write, and of the residual stream the block
    received. A block whose attention write is small relative to the stream it is added to
    cannot move the readout much whatever it attends to, which is one of the two things the
    late layers have to be checked for before their idleness is called a property of the
    computation rather than of the scale.
    """
    device = device or hooks.net_device(net)
    trunk = hooks.trunk_of(net)
    tokens = hooks.board_tokens(boards, device)
    store = {}
    handles = []
    for layer, block in enumerate(trunk.blocks):
        handles.append(block.proj.register_forward_hook(
            lambda module, args, output, layer=layer: store.__setitem__(("attn", layer), output)))
        handles.append(block.fc2.register_forward_hook(
            lambda module, args, output, layer=layer: store.__setitem__(("mlp", layer), output)))
    try:
        with torch.no_grad():
            intermediates = net(tokens, return_intermediates=True)[-1]
    finally:
        for handle in handles:
            handle.remove()

    streams = intermediates["residual_streams"]
    records = []
    for layer in range(len(trunk.blocks)):
        incoming = streams[layer - 1] if layer > 0 else None
        record = {
            "layer": int(layer),
            "attention_write_norm": float(store[("attn", layer)].norm(dim=-1).mean()),
            "mlp_write_norm": float(store[("mlp", layer)].norm(dim=-1).mean()),
            "outgoing_residual_norm": float(streams[layer].norm(dim=-1).mean()),
        }
        record["incoming_residual_norm"] = (
            float(incoming.norm(dim=-1).mean()) if incoming is not None else float("nan"))
        record["attention_write_share"] = (
            record["attention_write_norm"] / record["outgoing_residual_norm"])
        record["mlp_write_share"] = record["mlp_write_norm"] / record["outgoing_residual_norm"]
        records.append(record)
    return records


def residual_value_probe(net, boards, targets, train_frac=0.7, seed=0, device=None):
    """Held-out R^2 of a ridge regression from the pooled residual at each layer to a target.

    The value lens is the network's own readout applied early, which can only find what the
    readout's own direction finds. A fitted linear probe asks the other question: is the
    answer linearly present at that depth at all, whether or not the readout is pointed at
    it. Both are reported so the difference between the two is visible rather than assumed.
    """
    from .probes import RIDGE_LAMBDA, layer_activations

    device = device or hooks.net_device(net)
    activations = layer_activations(net, boards, pooled=True, device=device)
    targets = np.asarray(targets, dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(seed))
    order = rng.permutation(boards.shape[0])
    cut = int(round(train_frac * boards.shape[0]))
    train, test = order[:cut], order[cut:]

    records = []
    for layer, features in enumerate(activations):
        x = features.astype(np.float64)
        design = np.concatenate([x[train], np.ones((train.size, 1))], axis=1)
        gram = design.T @ design + RIDGE_LAMBDA * np.eye(design.shape[1])
        solution = np.linalg.solve(gram, design.T @ targets[train])
        prediction = x[test] @ solution[:-1] + solution[-1]
        residual = float(((targets[test] - prediction) ** 2).sum())
        total = float(((targets[test] - targets[test].mean()) ** 2).sum())
        records.append({
            "layer": int(layer),
            "n_train": int(train.size),
            "n_test": int(test.size),
            "probe_r2": float("nan") if total == 0 else 1.0 - residual / total,
        })
    return records


def value_lens_table(net, boards, device=None):
    """The lens value at every depth beside the network's own output, as a (n_layers+2, B) array.

    Row 0 is the embedding lens, rows 1 to n_layers are the lens after each block, and the
    last row is the unmodified network, which equals the last lens row by construction and is
    kept as the plumbing check.
    """
    trunk = hooks.trunk_of(net)
    rows = [make_lens_value_fn(net, layer, device=device)(boards)
            for layer in range(-1, trunk.config.n_layers)]
    rows.append(hooks.make_value_fn(net, device=device)(boards))
    return np.stack(rows)
