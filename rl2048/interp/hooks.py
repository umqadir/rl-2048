"""Activation access, residual-stream patching, and head mean-ablation on the shared trunk.

Everything the causal analyses do to a network happens through this module, so the
mechanism is written once and tested once. Nothing here changes rl2048.model: reading
activations reuses the trunk's own return_intermediates, and interventions are torch
forward hooks attached and removed around a single forward pass. That keeps the trained
network exactly as it was trained, and it keeps the interventions honest, since a hook
cannot quietly alter anything it is not attached to.

Two attachment points cover the interventions the pre-registration asks for.

Residual stream. A forward hook on trunk block L sees the block's output, which is the
residual stream after layer L shaped (B, 16, d_model), one vector per board cell. The
hook either overwrites a chosen set of cell positions with supplied values (activation
patching, H1 and H3) or adds a vector to them (probe-direction interventions, H2).
Patching all positions of a layer is the whole-layer case, and patching a subset is the
per-position case.

Attention heads. A forward pre-hook on block L's output projection sees the concatenated
per-head attention output, shaped (B, 16, d_model) with head h occupying channels
h*head_dim to (h+1)*head_dim. Those channels are exactly the per-head attention output
that the trunk reports as attention_per_head, which is why compute_head_means can gather
the reference means from a plain intermediates forward and write them back here.
Mean-ablation replaces a head's channels with its mean over a reference board
distribution, taken per cell position: positions are meaningful here (the trunk has
learned position embeddings), so a per-position mean removes what the head reads from
this particular board while leaving the positional baseline it would produce on an
average board.

The analyses are algorithm agnostic. Every function takes any trunk-based net, which is a
PolicyValueNet for PPO or a ValueNet for TD, and the small adapters at the bottom turn a
net into the decision-relevant readout for its algorithm: masked argmax and the logit gap
for PPO, afterstate value and the greedy one-ply decision for TD.
"""

import contextlib

import numpy as np
import torch

from .. import env
from .. import checkpoint
from ..model import PolicyValueNet, ValueNet, TrunkConfig, get_device, NEG_INF


def load_net_from_checkpoint(path, device=None):
    """Rebuild the network a checkpoint holds, and hand back the checkpoint record too.

    Returns (net, state). The algorithm chooses the head, exactly as rl2048.agents does
    when it builds an eval policy: a ppo checkpoint holds a PolicyValueNet and a td
    checkpoint a ValueNet. The net itself is returned rather than a policy because the
    interp analyses hook the trunk instead of only calling the policy.
    """
    device = device or get_device()
    state = checkpoint.load_checkpoint(path, map_location=device)
    config = TrunkConfig(**state["config"]["trunk"])
    net = (PolicyValueNet(config) if state["algo"] == "ppo" else ValueNet(config)).to(device)
    net.load_state_dict(state["model_state"])
    net.eval()
    return net, state


def is_policy_net(net):
    """Whether a net has action logits (PPO) rather than only a scalar value (TD)."""
    return hasattr(net.head, "policy")


def trunk_of(net):
    """The Trunk inside a PolicyValueNet or ValueNet, or the trunk itself if passed one."""
    return net.trunk if hasattr(net, "trunk") else net


def board_tokens(boards, device):
    """(B, 4, 4) int8 numpy boards -> (B, 16) long tensor on the device the net lives on."""
    if torch.is_tensor(boards):
        return boards.reshape(boards.shape[0], 16).long().to(device)
    boards = np.asarray(boards)
    return torch.from_numpy(np.ascontiguousarray(boards.reshape(boards.shape[0], 16))).long().to(device)


def net_device(net):
    """The device a net's parameters are on, so callers do not have to track it."""
    return next(net.parameters()).device


def forward_with_intermediates(net, boards, device=None):
    """Run a clean forward and return (outputs, intermediates).

    outputs is whatever the net returns without intermediates: (logits, value) for
    PolicyValueNet, value for ValueNet. intermediates is the trunk's own dict, holding
    residual_streams and attention_per_head per layer, final_residual, and pooled.
    """
    device = device or net_device(net)
    tokens = board_tokens(boards, device)
    with torch.no_grad():
        result = net(tokens, return_intermediates=True)
    outputs = result[:-1] if len(result) > 2 else result[0]
    return outputs, result[-1]


def _positions_list(positions, n_positions):
    """Normalize a position selection to a list of cell indices. None means every cell."""
    if positions is None:
        return list(range(n_positions))
    if np.isscalar(positions):
        return [int(positions)]
    return [int(p) for p in positions]


def _residual_hook(positions, values, add):
    """Forward hook that writes into (or adds to) a block's residual-stream output.

    The block returns (residual, head_out); only the residual is touched, and it is cloned
    rather than written in place so autograd and the caller's captured tensors stay valid.
    """

    def hook(module, args, output):
        residual, head_out = output
        residual = residual.clone()
        if add:
            residual[:, positions, :] = residual[:, positions, :] + values
        else:
            residual[:, positions, :] = values
        return residual, head_out

    return hook


def _head_ablation_pre_hook(heads, means, head_dim):
    """Forward pre-hook on a block's output projection that overwrites whole heads.

    means maps a head index to its reference mean of shape (16, head_dim), broadcast over
    the batch.
    """

    def hook(module, args):
        merged = args[0].clone()
        for head in heads:
            lo = head * head_dim
            merged[:, :, lo:lo + head_dim] = means[head].to(merged.dtype)
        return (merged,)

    return hook


@contextlib.contextmanager
def interventions(net, patches=None, deltas=None, ablations=None, head_means=None):
    """Attach interventions to a net for the duration of the block, then remove them all.

    patches and deltas are dicts {layer_index: (positions, values)}. positions is a
    sequence of cell indices or None for all sixteen; values is a tensor broadcastable to
    (B, len(positions), d_model). A patch overwrites, a delta adds.

    ablations is a list of (layer, head) pairs to mean-ablate, and head_means is the
    (n_layers, n_heads, 16, head_dim) reference tensor from compute_head_means. An empty
    or absent ablation list attaches nothing at all, so an "ablate nothing" run is the
    unablated run bit for bit rather than a numerically similar one.
    """
    trunk = trunk_of(net)
    n_positions = trunk.config.n_positions
    handles = []
    try:
        for layer, (positions, values) in (patches or {}).items():
            handles.append(trunk.blocks[layer].register_forward_hook(
                _residual_hook(_positions_list(positions, n_positions), values, add=False)))
        for layer, (positions, values) in (deltas or {}).items():
            handles.append(trunk.blocks[layer].register_forward_hook(
                _residual_hook(_positions_list(positions, n_positions), values, add=True)))
        if ablations:
            if head_means is None:
                raise ValueError("head ablation needs head_means from compute_head_means")
            by_layer = {}
            for layer, head in ablations:
                by_layer.setdefault(layer, []).append(head)
            for layer, heads in by_layer.items():
                block = trunk.blocks[layer]
                handles.append(block.proj.register_forward_pre_hook(
                    _head_ablation_pre_hook(heads, head_means[layer], block.head_dim)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def run_with_interventions(net, boards, patches=None, deltas=None, ablations=None,
                           head_means=None, device=None):
    """Forward pass under any combination of interventions. Returns the net's own output.

    That is (logits, value) for a PolicyValueNet and value for a ValueNet, as torch
    tensors on the net's device. With no interventions this is a plain forward.
    """
    device = device or net_device(net)
    tokens = board_tokens(boards, device)
    with interventions(net, patches=patches, deltas=deltas, ablations=ablations,
                       head_means=head_means):
        with torch.no_grad():
            return net(tokens)


def capture_residuals(net, boards, device=None):
    """Per-layer residual stream on a batch of boards, as a list of (B, 16, d_model) tensors."""
    _, intermediates = forward_with_intermediates(net, boards, device=device)
    return [r.detach() for r in intermediates["residual_streams"]]


def capture_head_outputs(net, boards, device=None):
    """Per-layer per-head attention output, as a list of (B, n_heads, 16, head_dim) tensors."""
    _, intermediates = forward_with_intermediates(net, boards, device=device)
    return [a.detach() for a in intermediates["attention_per_head"]]


def compute_head_means(net, reference_boards, device=None, batch_size=512):
    """Mean attention output of every head over a reference board distribution.

    Returns (n_layers, n_heads, 16, head_dim). The mean is taken over boards and kept
    per cell position, which is the ablation baseline described in the module docstring.
    Batching keeps a large reference suite off the accelerator all at once.
    """
    device = device or net_device(net)
    trunk = trunk_of(net)
    n_boards = reference_boards.shape[0]
    total = None
    for start in range(0, n_boards, batch_size):
        chunk = reference_boards[start:start + batch_size]
        heads = capture_head_outputs(net, chunk, device=device)
        summed = torch.stack([h.sum(dim=0) for h in heads])  # (n_layers, n_heads, 16, head_dim)
        total = summed if total is None else total + summed
    means = total / float(n_boards)
    if means.shape[0] != trunk.config.n_layers:
        raise AssertionError("head means do not cover every layer")
    return means


def all_head_pairs(net):
    """Every (layer, head) pair in the trunk, the full sweep H4 ablates one at a time."""
    config = trunk_of(net).config
    return [(layer, head) for layer in range(config.n_layers) for head in range(config.n_heads)]


def make_logit_fn(net, device=None, **intervention_kwargs):
    """Wrap a PolicyValueNet as a callable from (B, 4, 4) boards to (B, 4) numpy logits.

    Any intervention keywords accepted by run_with_interventions are applied to every
    call, so an ablated or patched net is still just a logit function to the analyses
    that consume it.
    """
    device = device or net_device(net)

    def logit_fn(boards):
        out = run_with_interventions(net, boards, device=device, **intervention_kwargs)
        logits = out[0] if isinstance(out, tuple) else out
        return logits.detach().float().cpu().numpy()

    return logit_fn


def make_value_fn(net, device=None, **intervention_kwargs):
    """Wrap any trunk-based net as a callable from (B, 4, 4) boards to (B,) numpy values.

    For a ValueNet this is the afterstate value it was trained on; for a PolicyValueNet it
    is the critic's state value.
    """
    device = device or net_device(net)

    def value_fn(boards):
        out = run_with_interventions(net, boards, device=device, **intervention_kwargs)
        value = out[1] if isinstance(out, tuple) else out
        return value.detach().float().cpu().numpy()

    return value_fn


def masked_logits(logits, legal):
    """Illegal actions pushed to a large negative logit, matching training and eval."""
    return np.where(legal, logits, float(NEG_INF))


def ppo_decision(logits, legal):
    """PPO's decision-relevant readout: the masked argmax and the gap behind it.

    Returns (actions, logit_gap). The action is the deterministic eval choice, argmax over
    legal logits, and -1 where no move is legal. The gap is the best legal logit minus the
    second best, which is how much the decision would have to move to flip; a board with a
    single legal move has no runner-up and gets a gap of nan.
    """
    masked = masked_logits(np.asarray(logits, dtype=np.float64), legal)
    actions = masked.argmax(axis=1).astype(np.int64)
    ordered = np.sort(masked, axis=1)[:, ::-1]
    n_legal = legal.sum(axis=1)
    gap = np.where(n_legal >= 2, ordered[:, 0] - ordered[:, 1], np.nan)
    actions[n_legal == 0] = -1
    return actions, gap


def afterstates(boards):
    """The four deterministic afterstates and merge rewards of a batch of boards.

    Returns (after_boards, rewards, legal) shaped (4, B, 4, 4), (4, B) and (B, 4). This is
    the one-ply expansion the TD policy acts on, kept here so the interp adapters do not
    each reimplement it.
    """
    n = boards.shape[0]
    after_boards = np.empty((4, n, 4, 4), dtype=np.int8)
    rewards = np.empty((4, n), dtype=np.float64)
    for a in range(4):
        nb, r, _ = env.move(boards, a)
        after_boards[a] = nb
        rewards[a] = r
    return after_boards, rewards, env.legal_moves(boards)


def td_action_values(value_fn, boards, reward_scale=128.0, gamma=1.0):
    """One-ply action values r / scale + gamma * V(afterstate) for every action.

    Returns (q, legal) with q shaped (B, 4) and illegal actions set to -inf, matching the
    acting rule in rl2048.td and the eval policy in rl2048.agents.
    """
    after_boards, rewards, legal = afterstates(boards)
    n = boards.shape[0]
    values = value_fn(after_boards.reshape(4 * n, 4, 4)).reshape(4, n)
    q = (rewards / reward_scale + gamma * values).T
    return np.where(legal, q, -np.inf), legal


def td_decision(value_fn, boards, reward_scale=128.0, gamma=1.0):
    """TD's decision-relevant readout: the greedy one-ply action and its action values.

    Returns (actions, q). Boards with no legal move get -1, as everywhere else.
    """
    q, legal = td_action_values(value_fn, boards, reward_scale=reward_scale, gamma=gamma)
    actions = q.argmax(axis=1).astype(np.int64)
    actions[~legal.any(axis=1)] = -1
    return actions, q
