"""Orbit-averaged acting for the stage-2 symmetry arm: V symmetrized over D4 at act time.

POST-REGISTRATION. Written after the stage-1 comparison was reported and frozen. It adds an
acting rule; it revises nothing, and no stage-1 artifact or number is touched.

What the arm tests. The trained value function is not D4-equivariant by construction: the
trunk bakes in no symmetry, and the stage-1 interpretability phase found that equivariance
did not emerge either. If that frame dependence is what limits tail play, then making the
value function agree across the eight orientations of the board should raise the share of
games that reach 2048 and above. The training-side intervention is in rl2048.td behind
TDConfig.symmetry_augment. This module holds the acting-side one.

load_td_orbit_policy scores an afterstate by the mean of V over the afterstate's eight D4
images instead of by V of the board as drawn. It is the same intervention applied at
inference time only, so it costs nothing to train and runs on any afterstate TD checkpoint,
including a control checkpoint. It is a secondary, separately labeled evaluation; the
primary evaluation of every arm uses the raw one-ply argmax in rl2048.agents so the harness
is identical across arms.

Everything else this arm needs already exists and is used rather than reimplemented: the
evaluation seeds and the budget in rl2048.stage2, the tail statistics and the difference
bootstrap in rl2048.stage2.tail, and the game loop in rl2048.evaluate. One implementation of
a statistic means two arms cannot differ by their reporting code.
"""

import numpy as np
import torch

from . import env
from . import checkpoint
from . import symmetry
from .model import ValueNet, TrunkConfig, get_device


def _trunk_config_from_dict(config_dict):
    """Rebuild the TrunkConfig stored inside a saved training config."""
    return TrunkConfig(**config_dict["trunk"])


def load_td_orbit_policy(checkpoint_path, device=None, elements=symmetry.D4_ELEMENTS):
    """Afterstate TD policy that scores each afterstate by V averaged over its D4 orbit.

    Identical to rl2048.agents.load_td_policy except for the value term: instead of
    V(afterstate), the action value uses the mean over g in D4 of V(g(afterstate)). The value
    of a 2048 afterstate is invariant under D4, since a rotated or reflected board plays out
    identically, so averaging over the orbit is an unbiased symmetrization of an
    unconstrained value function and whatever it changes is exactly the frame dependence the
    arm is about. The resulting acting rule is exactly D4-equivariant, which the tests
    assert and which the raw rule fails.

    The immediate reward is untouched: merge reward is already invariant under D4, so it is
    added once, outside the average. Illegal actions are masked and a board with no legal
    move returns -1, which is the contract the frozen eval harness assumes of every policy.

    The eight images are evaluated as eight forwards of the batch shape the control policy
    already uses, rather than one forward of eight times the boards, so memory does not grow
    with the number of games in flight.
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
        flat = after_boards.reshape(4 * n, 4, 4)
        v_sum = torch.zeros(4 * n, device=device)
        with torch.no_grad():
            for element in elements:
                image = element.transform(flat).reshape(4 * n, 16)
                v_sum += net(torch.from_numpy(image).to(device).long())
        v_after = (v_sum / len(elements)).reshape(4, n)
        q = torch.from_numpy(after_reward / scale).to(device) + gamma * v_after
        legal_t = torch.from_numpy(legal).to(device).transpose(0, 1)
        q = q.masked_fill(~legal_t, float("-inf"))
        actions = q.argmax(dim=0).cpu().numpy().astype(np.int64)
        actions[~legal.any(axis=1)] = -1
        return actions

    return policy
