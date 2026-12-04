"""Eval-policy adapters for the trained agents.

Each function loads a checkpoint and returns a policy callable with the same signature
as the baselines in rl2048.baselines: f(boards, rng) -> actions, where boards is
(B, 4, 4) int8 and actions is (B,) int64 holding the chosen action (0..3) or -1 when a
board has no legal move. Action selection is deterministic, matching the pre-registered
eval protocol: PPO takes the argmax over masked logits, and TD takes the greedy one-ply
argmax of r / scale + V(afterstate). Inference runs batched on the training device
(MPS when available) under torch.no_grad.

load_ppo_sampled_policy is the one exception: it samples from the masked softmax and
exists only for the supplementary argmax-versus-sampled analysis disclosed in
docs/PROTOCOL.md section 8. It is not used by the pre-registered evaluation.
"""

import numpy as np
import torch

from . import env
from . import checkpoint
from .model import ValueNet, TrunkConfig, build_ppo_net_from_config, get_device, NEG_INF


def _trunk_config_from_dict(config_dict):
    """Rebuild the TrunkConfig stored inside a saved training config."""
    return TrunkConfig(**config_dict["trunk"])


def load_ppo_policy(checkpoint_path, device=None):
    """Return a deterministic PPO eval policy from a checkpoint.

    The policy masks illegal logits and takes the argmax; boards with no legal move
    return -1.
    """
    device = device or get_device()
    state = checkpoint.load_checkpoint(checkpoint_path, map_location=device)
    net = build_ppo_net_from_config(state["config"]).to(device)
    net.load_state_dict(state["model_state"])
    net.eval()

    def policy(boards, rng=None):
        legal = env.legal_moves(boards)
        tokens = torch.from_numpy(boards.reshape(boards.shape[0], 16)).to(device).long()
        legal_t = torch.from_numpy(legal).to(device)
        with torch.no_grad():
            logits, _ = net(tokens)
            masked = logits.masked_fill(~legal_t, NEG_INF)
            actions = masked.argmax(dim=-1).cpu().numpy().astype(np.int64)
        actions[~legal.any(axis=1)] = -1
        return actions

    return policy


def load_ppo_sampled_policy(checkpoint_path, device=None):
    """Return a PPO eval policy that samples from the masked softmax.

    Supplementary analysis only, not part of the pre-registered protocol (see the dated
    2026-07-20 entry in docs/PROTOCOL.md section 8). PPO's objective is the
    expected return of its sampled policy, so this adapter measures the object PPO
    actually optimizes; the pre-registered deterministic argmax number remains the
    headline. Sampling draws from the harness-provided generator, so a whole evaluate()
    call stays deterministic given the harness's fixed policy seed.
    """
    device = device or get_device()
    state = checkpoint.load_checkpoint(checkpoint_path, map_location=device)
    net = build_ppo_net_from_config(state["config"]).to(device)
    net.load_state_dict(state["model_state"])
    net.eval()

    def policy(boards, rng):
        legal = env.legal_moves(boards)
        tokens = torch.from_numpy(boards.reshape(boards.shape[0], 16)).to(device).long()
        legal_t = torch.from_numpy(legal).to(device)
        with torch.no_grad():
            logits, _ = net(tokens)
            masked = logits.masked_fill(~legal_t, NEG_INF)
            probs = torch.softmax(masked, dim=-1).cpu().numpy()
        # Vectorized inverse-CDF sampling from the harness generator. Illegal actions
        # have probability zero; the argmax fallback covers the floating-point edge
        # where the row's cumulative sum falls a hair short of the drawn uniform.
        cdf = np.cumsum(probs, axis=1)
        u = rng.random(probs.shape[0])
        actions = (cdf < u[:, None]).sum(axis=1).clip(0, 3).astype(np.int64)
        rows = np.arange(actions.size)
        bad = probs[rows, actions] <= 0.0
        if bad.any():
            actions[bad] = probs[bad].argmax(axis=1)
        actions[~legal.any(axis=1)] = -1
        return actions

    return policy


def load_td_policy(checkpoint_path, device=None):
    """Return a deterministic afterstate TD eval policy from a checkpoint.

    The policy scores each legal action by r / scale + V(afterstate) and takes the
    argmax; boards with no legal move return -1. The reward scale is read from the saved
    config so the immediate-reward and value terms are weighted exactly as in training.
    """
    device = device or get_device()
    state = checkpoint.load_checkpoint(checkpoint_path, map_location=device)
    net = ValueNet(_trunk_config_from_dict(state["config"])).to(device)
    net.load_state_dict(state["model_state"])
    net.eval()
    scale = state["config"]["reward_scale"]
    gamma = state["config"].get("gamma", 1.0)

    def policy(boards, rng=None):
        n = boards.shape[0]
        legal = env.legal_moves(boards)
        after_boards = np.empty((4, n, 4, 4), dtype=np.int8)
        after_reward = np.empty((4, n), dtype=np.float32)
        for a in range(4):
            nb, r, _ = env.move(boards, a)
            after_boards[a] = nb
            after_reward[a] = r
        tokens = torch.from_numpy(after_boards.reshape(4 * n, 16)).to(device).long()
        with torch.no_grad():
            v_after = net(tokens).reshape(4, n)
        q = torch.from_numpy(after_reward / scale).to(device) + gamma * v_after
        legal_t = torch.from_numpy(legal).to(device).transpose(0, 1)
        q = q.masked_fill(~legal_t, float("-inf"))
        actions = q.argmax(dim=0).cpu().numpy().astype(np.int64)
        actions[~legal.any(axis=1)] = -1
        return actions

    return policy
