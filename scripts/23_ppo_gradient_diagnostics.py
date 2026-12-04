"""Gradient norms of the PPO loss terms on the shared trunk, at saved main-run checkpoints.

Example:
  python scripts/23_ppo_gradient_diagnostics.py [--runs-dir ~/ml-data/rl-2048/runs]

Per checkpoint: 256 environments played by the checkpoint's own sampled policy for 400
moves (episodes reset as they end), then a 64-step rollout; GAE and returns exactly as in
rl2048/ppo.py with the frozen config. On that batch of 16,384 states, the gradient of each
loss term with respect to the trunk parameters: clipped-surrogate policy loss (ratio 1),
value_coef times the value MSE, and entropy_coef times the entropy bonus. Also the
explained variance of the value head on the rollout returns. CPU, fixed seeds.
Writes results/ppo_gradient_diagnostics.json. Needs the main-run checkpoints.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from rl2048 import checkpoint, env
from rl2048.model import build_ppo_net_from_config
from rl2048.ppo import PPOConfig, _entropy, _masked_log_probs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
DEFAULT_RUNS_DIR = os.path.expanduser("~/ml-data/rl-2048/runs")

CHECKPOINT_STEPS = (425_984, 1_605_632, 5_013_504, 50_003_968)
N_ENVS, BURN_IN, T = 256, 400, 64
CPU = torch.device("cpu")


def measure(net, config, seed):
    rng = np.random.Generator(np.random.PCG64(1000 + seed))
    torch.manual_seed(1000 + seed)
    boards = env.reset(N_ENVS, rng)
    obs, acts, masks, vals, rews, dones = [], [], [], [], [], []
    for t in range(BURN_IN + T):
        legal = env.legal_moves(boards)
        tokens = torch.from_numpy(boards.reshape(N_ENVS, 16)).long()
        legal_t = torch.from_numpy(legal)
        with torch.no_grad():
            logits, value = net(tokens)
            action = torch.multinomial(_masked_log_probs(logits, legal_t).exp(), 1).squeeze(-1)
        new_boards, reward, _, done = env.step(boards, action.numpy().astype(np.int64), rng)
        if t >= BURN_IN:
            obs.append(tokens)
            acts.append(action)
            masks.append(legal_t)
            vals.append(value)
            rews.append(torch.from_numpy((reward / config.reward_scale).astype(np.float32)))
            dones.append(torch.from_numpy(done.astype(np.float32)))
        if done.any():
            idx = np.where(done)[0]
            new_boards[idx] = env.reset(idx.size, rng)
        boards = new_boards
    with torch.no_grad():
        _, last_val = net(torch.from_numpy(boards.reshape(N_ENVS, 16)).long())
    vals, rews, dones = torch.stack(vals), torch.stack(rews), torch.stack(dones)
    adv = torch.zeros(T, N_ENVS)
    last_gae = torch.zeros(N_ENVS)
    for t in reversed(range(T)):
        next_val = last_val if t == T - 1 else vals[t + 1]
        nonterminal = 1.0 - dones[t]
        delta = rews[t] + config.gamma * next_val * nonterminal - vals[t]
        last_gae = delta + config.gamma * config.gae_lambda * nonterminal * last_gae
        adv[t] = last_gae
    returns = (adv + vals).reshape(-1)
    b_vals = vals.reshape(-1)
    b_adv = adv.reshape(-1)
    b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

    b_obs, b_acts, b_masks = torch.cat(obs), torch.cat(acts), torch.cat(masks)
    logits, value = net(b_obs)
    log_probs = _masked_log_probs(logits, b_masks)
    new_logp = log_probs.gather(-1, b_acts[:, None]).squeeze(-1)
    ratio = (new_logp - new_logp.detach()).exp()
    terms = {
        "policy": -(ratio * b_adv).mean(),
        "value": config.value_coef * F.mse_loss(value, returns),
        "entropy": -config.entropy_coef * _entropy(log_probs, b_masks).mean(),
    }
    trunk = list(net.trunk.parameters())
    flat = {}
    for name, loss in terms.items():
        grads = torch.autograd.grad(loss, trunk, retain_graph=True, allow_unused=True)
        flat[name] = torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                                for g, p in zip(grads, trunk)])
    norms = {name: float(g.norm()) for name, g in flat.items()}
    cosine = float(flat["policy"] @ flat["value"] / (flat["policy"].norm() * flat["value"].norm()))
    return {
        "trunk_grad_norm": norms,
        "value_to_policy_ratio": norms["value"] / norms["policy"],
        "policy_value_cosine": cosine,
        "explained_variance": float(1 - torch.var(returns - b_vals) / torch.var(returns)),
        "return_mean": float(returns.mean()),
        "return_std": float(returns.std()),
        "value_mse": float(F.mse_loss(b_vals, returns)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR)
    args = parser.parse_args()
    config = PPOConfig()
    rows = []
    for seed in (0, 1, 2):
        for steps in CHECKPOINT_STEPS:
            path = os.path.join(checkpoint.run_dir(args.runs_dir, "ppo", seed),
                                f"ckpt_{steps:012d}.pt")
            if not os.path.exists(path):
                sys.exit(f"checkpoint not found: {path}")
            state = checkpoint.load_checkpoint(path, map_location=CPU)
            net = build_ppo_net_from_config(state["config"]).to(CPU)
            net.load_state_dict(state["model_state"])
            row = {"seed": seed, "env_steps": steps, **measure(net, config, seed)}
            rows.append(row)
            print(f"ppo seed {seed} {steps:>11,}  value/policy {row['value_to_policy_ratio']:6.1f}"
                  f"  cosine {row['policy_value_cosine']:+.2f}"
                  f"  EV {row['explained_variance']:.2f}  return std {row['return_std']:.2f}",
                  flush=True)
    out_path = os.path.join(RESULTS_DIR, "ppo_gradient_diagnostics.json")
    with open(out_path, "w") as f:
        json.dump({"checkpoints": "ppo_seed{0,1,2}/ckpt_<env_steps>.pt",
                   "n_envs": N_ENVS, "burn_in_moves": BURN_IN, "rollout_len": T,
                   "rows": rows}, f, indent=2)
        f.write("\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
