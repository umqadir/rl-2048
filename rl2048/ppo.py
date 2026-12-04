"""PPO for 2048, from scratch and vectorized, on the shared transformer trunk.

The agent is an on-policy actor-critic over board states. Rollouts run over many
parallel environments at once; each env is stepped with a shared numpy Generator in
training mode. Illegal actions are masked at the logits (set to a large negative value
before the softmax) so the policy only ever samples a legal move, which means every
board handed to the network already has at least one legal move; boards that terminate
are reset before the next action. Because 2048 games always end naturally, there is no
time-limit truncation to reason about: done means the next state has no value.

Reward handling is deliberately simple and declared. The per-step training reward is
the merge reward divided by a fixed constant (reward_scale, default 128). No running
reward normalizer is used. Advantages are normalized per batch, which is standard. The
optimization is GAE(lambda) advantages, the clipped surrogate policy objective, a plain
(unclipped) mean-squared-error value loss, an entropy bonus, global-norm gradient
clipping, and Adam. Every hyperparameter lives in PPOConfig. The defaults there are the
configuration frozen in docs/PROTOCOL.md for the main runs.

Two options default off, so the defaults reproduce the main runs: shared_trunk=False
gives the value function its own trunk (rl2048.model.SplitPolicyValueNet) and clips the
policy and value gradients separately, and value_norm=True trains the value head on
returns normalized by running statistics (rl2048.model.RunningMeanStd), denormalizing
its output for GAE. docs/PPO_PILOTS.md lists the configurations that use them.

No D4 symmetry data augmentation is used anywhere. The interpretability phase studies
whether equivariance emerges, so it must not be baked into training.

Evaluation always uses raw game score (see rl2048.evaluate); the scaling here only
shapes the optimization target.
"""

import os
import json
import time
from collections import deque
from dataclasses import dataclass, field, asdict

import numpy as np
import torch
import torch.nn.functional as F

from . import env
from . import checkpoint
from .model import TrunkConfig, build_ppo_net, get_device, NEG_INF


@dataclass
class PPOConfig:
    n_envs: int = 512
    rollout_len: int = 64          # T, steps collected per env before each update
    gamma: float = 0.997
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 3
    minibatches: int = 8
    lr: float = 1e-3
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 5.0
    reward_scale: float = 128.0
    shared_trunk: bool = True      # False: separate value trunk, gradients clipped per network
    value_norm: bool = False       # True: value head predicts running-normalized returns
    trunk: TrunkConfig = field(default_factory=TrunkConfig)


def _masked_log_probs(logits, legal_mask):
    """Log-softmax over legal actions only. Illegal entries get a large negative logit."""
    masked = logits.masked_fill(~legal_mask, NEG_INF)
    return F.log_softmax(masked, dim=-1)


def _entropy(log_probs, legal_mask):
    """Entropy of the masked categorical. Illegal entries contribute zero."""
    probs = log_probs.exp()
    terms = (probs * log_probs).masked_fill(~legal_mask, 0.0)
    return -terms.sum(dim=-1)


def train(config, total_env_steps, checkpoint_dir, log_path, seed, resume=False):
    """Run PPO to total_env_steps, logging one JSONL line per update.

    Each update consumes n_envs * rollout_len env steps. A JSONL line is written after
    every update with env_steps, wall_time, mean_score_recent_completed_games,
    mean_episode_length, policy_loss, value_loss, entropy, approx_kl, clip_frac, and
    grad_norm; a throughput line is printed alongside. Checkpoints follow the log-spaced
    schedule in rl2048.checkpoint.
    """
    device = get_device()
    torch.manual_seed(seed)
    rng = np.random.Generator(np.random.PCG64(seed))

    n = config.n_envs
    t_steps = config.rollout_len
    scale = config.reward_scale

    net = build_ppo_net(config.trunk, config.shared_trunk, config.value_norm).to(device)
    return_rms = getattr(net, "return_rms", None)
    optimizer = torch.optim.Adam(net.parameters(), lr=config.lr)

    env_steps = 0
    wall_offset = 0.0
    if resume:
        state = checkpoint.load_latest(checkpoint_dir, "ppo", seed, map_location=device)
        if state is not None:
            net.load_state_dict(state["model_state"])
            optimizer.load_state_dict(state["optimizer_state"])
            env_steps = state["env_steps"]
            wall_offset = state["wall_time"]
            print(f"resumed ppo seed {seed} at env_steps {env_steps}", flush=True)

    schedule = checkpoint.checkpoint_schedule(total_env_steps)
    next_ckpt = [t for t in schedule if t > env_steps]
    config_dict = asdict(config)

    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    log_file = open(log_path, "a")

    boards = env.reset(n, rng)
    ep_score = np.zeros(n, dtype=np.int64)
    ep_len = np.zeros(n, dtype=np.int64)
    recent_scores = deque(maxlen=200)
    recent_lens = deque(maxlen=200)

    obs = torch.zeros(t_steps, n, config.trunk.n_positions, dtype=torch.long, device=device)
    acts = torch.zeros(t_steps, n, dtype=torch.long, device=device)
    logp = torch.zeros(t_steps, n, device=device)
    vals = torch.zeros(t_steps, n, device=device)
    rews = torch.zeros(t_steps, n, device=device)
    dones = torch.zeros(t_steps, n, device=device)
    masks = torch.zeros(t_steps, n, 4, dtype=torch.bool, device=device)

    start_wall = time.perf_counter()
    last_latest_wall = start_wall
    LATEST_EVERY_SECS = 600.0  # cheap resume point between log-spaced checkpoints

    while env_steps < total_env_steps:
        update_start = time.perf_counter()

        # Collect a rollout of t_steps across all n envs.
        for t in range(t_steps):
            legal = env.legal_moves(boards)
            tokens = torch.from_numpy(boards.reshape(n, 16)).to(device).long()
            legal_t = torch.from_numpy(legal).to(device)
            with torch.no_grad():
                logits, value = net(tokens)
                log_probs = _masked_log_probs(logits, legal_t)
                probs = log_probs.exp()
                action = torch.multinomial(probs, 1).squeeze(-1)
                chosen_logp = log_probs.gather(-1, action[:, None]).squeeze(-1)

            actions_np = action.cpu().numpy().astype(np.int64)
            new_boards, reward_np, changed, done_np = env.step(boards, actions_np, rng)

            obs[t] = tokens
            acts[t] = action
            logp[t] = chosen_logp
            vals[t] = value if return_rms is None else return_rms.denormalize(value)
            masks[t] = legal_t
            rews[t] = torch.from_numpy((reward_np / scale).astype(np.float32)).to(device)
            dones[t] = torch.from_numpy(done_np.astype(np.float32)).to(device)

            ep_score += reward_np
            ep_len += 1
            if done_np.any():
                idx = np.where(done_np)[0]
                for i in idx:
                    recent_scores.append(int(ep_score[i]))
                    recent_lens.append(int(ep_len[i]))
                fresh = env.reset(idx.size, rng)
                new_boards[idx] = fresh
                ep_score[idx] = 0
                ep_len[idx] = 0
            boards = new_boards

        # Bootstrap value of the state that follows the last collected step.
        with torch.no_grad():
            tokens = torch.from_numpy(boards.reshape(n, 16)).to(device).long()
            _, last_val = net(tokens)
            if return_rms is not None:
                last_val = return_rms.denormalize(last_val)

        # GAE(lambda). done means the next state carries no value.
        adv = torch.zeros(t_steps, n, device=device)
        last_gae = torch.zeros(n, device=device)
        for t in reversed(range(t_steps)):
            next_val = last_val if t == t_steps - 1 else vals[t + 1]
            next_nonterminal = 1.0 - dones[t]
            delta = rews[t] + config.gamma * next_val * next_nonterminal - vals[t]
            last_gae = delta + config.gamma * config.gae_lambda * next_nonterminal * last_gae
            adv[t] = last_gae
        returns = adv + vals

        # Flatten the (T, N) rollout and run the PPO epochs over minibatches.
        b_obs = obs.reshape(t_steps * n, config.trunk.n_positions)
        b_acts = acts.reshape(-1)
        b_logp = logp.reshape(-1)
        b_masks = masks.reshape(t_steps * n, 4)
        b_adv = adv.reshape(-1)
        b_ret = returns.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        if return_rms is not None:
            return_rms.update(b_ret)
            b_ret = return_rms.normalize(b_ret)

        batch_size = t_steps * n
        minibatch_size = batch_size // config.minibatches

        pg_losses, v_losses, entropies, kls, clip_fracs, grad_norms = [], [], [], [], [], []
        policy_grad_norms, value_grad_norms = [], []
        for _ in range(config.epochs):
            perm = torch.randperm(batch_size, device=device)
            for start in range(0, batch_size, minibatch_size):
                mb = perm[start:start + minibatch_size]
                logits, value = net(b_obs[mb])
                log_probs = _masked_log_probs(logits, b_masks[mb])
                new_logp = log_probs.gather(-1, b_acts[mb][:, None]).squeeze(-1)
                entropy = _entropy(log_probs, b_masks[mb]).mean()

                ratio = (new_logp - b_logp[mb]).exp()
                adv_mb = b_adv[mb]
                surr1 = ratio * adv_mb
                surr2 = torch.clamp(ratio, 1 - config.clip, 1 + config.clip) * adv_mb
                pg_loss = -torch.min(surr1, surr2).mean()
                v_loss = F.mse_loss(value, b_ret[mb])
                loss = pg_loss + config.value_coef * v_loss - config.entropy_coef * entropy

                optimizer.zero_grad()
                loss.backward()
                if config.shared_trunk:
                    grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(),
                                                               config.max_grad_norm)
                else:
                    gn_policy = torch.nn.utils.clip_grad_norm_(net.policy_parameters(),
                                                               config.max_grad_norm)
                    gn_value = torch.nn.utils.clip_grad_norm_(net.value_parameters(),
                                                              config.max_grad_norm)
                    grad_norm = torch.sqrt(gn_policy ** 2 + gn_value ** 2)
                    policy_grad_norms.append(float(gn_policy))
                    value_grad_norms.append(float(gn_value))
                optimizer.step()

                with torch.no_grad():
                    log_ratio = new_logp - b_logp[mb]
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    clip_frac = (torch.abs(ratio - 1) > config.clip).float().mean()
                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())
                entropies.append(entropy.item())
                kls.append(approx_kl.item())
                clip_fracs.append(clip_frac.item())
                grad_norms.append(float(grad_norm))

        env_steps += t_steps * n
        wall_time = wall_offset + (time.perf_counter() - start_wall)
        update_steps = t_steps * n
        steps_per_sec = update_steps / (time.perf_counter() - update_start)

        mean_score = float(np.mean(recent_scores)) if recent_scores else None
        mean_len = float(np.mean(recent_lens)) if recent_lens else None
        record = {
            "env_steps": env_steps,
            "wall_time": wall_time,
            "mean_score_recent_completed_games": mean_score,
            "mean_episode_length": mean_len,
            "policy_loss": float(np.mean(pg_losses)),
            "value_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(entropies)),
            "approx_kl": float(np.mean(kls)),
            "clip_frac": float(np.mean(clip_fracs)),
            "grad_norm": float(np.mean(grad_norms)),
        }
        if not config.shared_trunk:
            record["grad_norm_policy"] = float(np.mean(policy_grad_norms))
            record["grad_norm_value"] = float(np.mean(value_grad_norms))
        log_file.write(json.dumps(record) + "\n")
        log_file.flush()
        score_str = f"{mean_score:.1f}" if mean_score is not None else "n/a"
        print(f"ppo seed {seed} steps {env_steps:>10} | {steps_per_sec:>8.0f} env-steps/s | "
              f"score {score_str} | ent {record['entropy']:.3f} | kl {record['approx_kl']:.4f}",
              flush=True)

        while next_ckpt and env_steps >= next_ckpt[0]:
            checkpoint.save_checkpoint(checkpoint_dir, "ppo", seed, env_steps, net,
                                       optimizer, config_dict, wall_time)
            next_ckpt.pop(0)
            last_latest_wall = time.perf_counter()

        if time.perf_counter() - last_latest_wall > LATEST_EVERY_SECS:
            checkpoint.save_checkpoint(checkpoint_dir, "ppo", seed, env_steps, net,
                                       optimizer, config_dict,
                                       wall_offset + (time.perf_counter() - start_wall),
                                       latest_only=True)
            last_latest_wall = time.perf_counter()

    checkpoint.save_checkpoint(checkpoint_dir, "ppo", seed, env_steps, net,
                               optimizer, config_dict,
                               wall_offset + (time.perf_counter() - start_wall))
    log_file.close()
    return net
