"""Afterstate TD(0) for 2048, from scratch and vectorized, on the shared trunk.

This follows the afterstate temporal-difference method that is the domain-appropriate
way to learn 2048 (Szubert and Jaskowski, "Temporal Difference Learning of N-tuple
Networks for the Game 2048", 2014). The network learns V(s'), the value of an
afterstate: the deterministic board that results from a move before the random tile
spawns. The move dynamics are known and deterministic, so acting can look one ply ahead
without a learned model of the move; only the spawn is left to the environment.

Acting. From state s, for each legal action a the environment computes the afterstate
s'_a and the merge reward r_a deterministically. The action value is r_a / scale +
V(s'_a), evaluated for all legal afterstates of all envs in one batched forward. The
policy takes the argmax, with epsilon-greedy exploration over the legal actions;
epsilon anneals linearly from eps_start to eps_end over the first eps_fraction of
training and stays at eps_end after.

Learning. Index the moves of a game by m: move m from state s_m yields reward rw_m and
afterstate ap_m, then a tile spawns to give s_(m+1). The value of an afterstate is the
sum of future rewards after it, so the afterstate recursion is

    V(ap_m) = rw_(m+1) + gamma * V(ap_(m+1)),

where rw_(m+1) is the reward of the next move and ap_(m+1) its afterstate. Concretely,
when the agent takes the next move it updates the previous afterstate ap_m toward
rw_(m+1) / scale + gamma * V(ap_(m+1)). If instead the spawn after ap_m leads to a
terminal state (no legal move), then ap_m is the last afterstate of the game: no reward
follows it, so its target is exactly 0. This terminal target is applied at the step that
discovers termination. gamma defaults to 1 (undiscounted), the standard choice for 2048.

The update is semi-gradient TD(0): mean-squared error between V(ap_prev) and the
stop-gradient target, over the N parallel envs each step, with Adam and global-norm
gradient clipping. Rewards are divided by the same fixed constant (reward_scale,
default 128) as PPO, which keeps learned values in a sane range.

No D4 symmetry data augmentation is used by default, which is the recipe the frozen
stage-1 comparison ran. TDConfig.symmetry_augment is an opt-in flag added after that
comparison was reported, for the post-registration stage-2 symmetry-augmentation arm: it
leaves acting, the targets, and every hyperparameter alone and only replaces each update
batch of afterstates with all eight D4 images of those afterstates, every image regressed
toward the same scalar target. With the flag off, this module is byte-for-byte the stage-1
recipe in behaviour. Evaluation always uses raw game score.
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
from . import symmetry
from .model import ValueNet, TrunkConfig, get_device


@dataclass
class TDConfig:
    n_envs: int = 512
    lr: float = 1e-4
    gamma: float = 1.0             # undiscounted afterstate returns, standard for 2048
    reward_scale: float = 128.0
    eps_start: float = 0.10
    eps_end: float = 0.0
    eps_fraction: float = 0.5      # anneal epsilon over the first half of training
    max_grad_norm: float = 0.5
    update_every: int = 1          # env steps of gradient accumulation per optimizer step
    log_every: int = 200           # optimizer steps between JSONL log lines
    symmetry_augment: bool = False  # off is the stage-1 recipe; see the module docstring
    trunk: TrunkConfig = field(default_factory=TrunkConfig)


def _epsilon(config, env_steps, total_env_steps):
    """Linear anneal from eps_start to eps_end over the first eps_fraction of training."""
    horizon = config.eps_fraction * total_env_steps
    if horizon <= 0:
        return config.eps_end
    frac = min(1.0, env_steps / horizon)
    return config.eps_start + (config.eps_end - config.eps_start) * frac


def orbit_augment(boards, target, elements=symmetry.D4_ELEMENTS):
    """Replace an update batch with all D4 images of its boards, each keeping its target.

    Used only by the stage-2 symmetry-augmentation arm (TDConfig.symmetry_augment). Boards
    is (K, 4, 4) and target is (K,); the result is (8K, 4, 4) and (8K,), the images
    concatenated in element order with the targets tiled the same way, so image g of board
    i sits at row g * K + i and carries target i. The value of an afterstate is invariant
    under D4, so every image of a board is regressed toward that board's one scalar target.
    """
    augmented = np.concatenate([element.transform(boards) for element in elements], axis=0)
    return augmented, target.repeat(len(elements))


def train(config, total_env_steps, checkpoint_dir, log_path, seed, resume=False, algo="td"):
    """Run afterstate TD(0) to total_env_steps, logging JSONL lines periodically.

    Each env step advances all n_envs envs by one move (env_steps grows by n_envs). A
    JSONL line is written every log_every optimizer steps with env_steps, wall_time,
    mean_score_recent_completed_games, mean_episode_length, td_loss, value_mean,
    epsilon, and grad_norm; a throughput line is printed alongside. Checkpoints follow
    the log-spaced schedule in rl2048.checkpoint.

    algo names the run on disk ({checkpoint_dir}/{algo}_seed{seed}) and in the checkpoint
    payload. It defaults to "td", so the stage-1 recipe writes exactly where it always
    did; a variant arm passes its own name so its checkpoints cannot be confused with the
    stage-1 runs by anything that walks a runs directory.
    """
    device = get_device()
    torch.manual_seed(seed)
    rng = np.random.Generator(np.random.PCG64(seed))

    n = config.n_envs
    scale = config.reward_scale
    idx_all = np.arange(n)

    net = ValueNet(config.trunk).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=config.lr)

    env_steps = 0
    wall_offset = 0.0
    if resume:
        state = checkpoint.load_latest(checkpoint_dir, algo, seed, map_location=device)
        if state is not None:
            net.load_state_dict(state["model_state"])
            optimizer.load_state_dict(state["optimizer_state"])
            env_steps = state["env_steps"]
            wall_offset = state["wall_time"]
            print(f"resumed {algo} seed {seed} at env_steps {env_steps}", flush=True)

    schedule = checkpoint.checkpoint_schedule(total_env_steps)
    next_ckpt = [t for t in schedule if t > env_steps]
    config_dict = asdict(config)

    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    log_file = open(log_path, "a")

    boards = env.reset(n, rng)
    sp_prev = np.zeros((n, 4, 4), dtype=np.int8)   # previous afterstate per env
    has_prev = np.zeros(n, dtype=bool)             # whether env has a pending prev to update
    ep_score = np.zeros(n, dtype=np.int64)
    ep_len = np.zeros(n, dtype=np.int64)
    recent_scores = deque(maxlen=200)
    recent_lens = deque(maxlen=200)

    optimizer.zero_grad()
    opt_step_count = 0
    accum_count = 0
    last_logged_opt_step = -1
    last_grad_norm = 0.0
    start_wall = time.perf_counter()
    last_latest_wall = start_wall
    LATEST_EVERY_SECS = 600.0  # cheap resume point between log-spaced checkpoints

    while env_steps < total_env_steps:
        step_start = time.perf_counter()
        eps = _epsilon(config, env_steps, total_env_steps)

        legal = env.legal_moves(boards)  # (n, 4)

        # Expand the up-to-four legal afterstates of every env (loop over actions, not
        # over boards) and evaluate V over all of them in one batched forward.
        after_boards = np.empty((4, n, 4, 4), dtype=np.int8)
        after_reward = np.empty((4, n), dtype=np.float32)  # raw merge reward per action
        for a in range(4):
            nb, r, _ = env.move(boards, a)
            after_boards[a] = nb
            after_reward[a] = r
        after_tokens = torch.from_numpy(after_boards.reshape(4 * n, 16)).to(device).long()
        with torch.no_grad():
            v_after = net(after_tokens).reshape(4, n)  # V(afterstate) per action per env
        reward_scaled = torch.from_numpy(after_reward / scale).to(device)
        q = reward_scaled + config.gamma * v_after     # (4, n)
        legal_t = torch.from_numpy(legal).to(device).transpose(0, 1)  # (4, n)
        q = q.masked_fill(~legal_t, float("-inf"))

        greedy = q.argmax(dim=0)  # (n,)

        # Epsilon-greedy over legal actions.
        priority = torch.rand(n, 4, device=device)
        priority = priority.masked_fill(~torch.from_numpy(legal).to(device), -1.0)
        random_action = priority.argmax(dim=1)
        explore = torch.rand(n, device=device) < eps
        action = torch.where(explore, random_action, greedy)

        action_np = action.cpu().numpy()
        chosen_after = after_boards[action_np, idx_all]         # (n, 4, 4)
        chosen_reward_raw = after_reward[action_np, idx_all]    # (n,) raw merge reward
        chosen_reward_scaled = chosen_reward_raw / scale        # (n,) training-scale reward
        chosen_v = v_after[action, torch.from_numpy(idx_all).to(device)]  # (n,) detached target part

        # Spawn a tile on every chosen afterstate (all chosen actions are legal, so all
        # boards moved) and flag terminal next states.
        s_next = env.spawn_batch(chosen_after, rng)
        done = ~env.legal_moves(s_next).any(axis=1)

        # Build this step's TD update batch: previous afterstates targeted by the current
        # reward and value, plus this step's afterstates that just terminated (target 0).
        target_prev = torch.from_numpy(chosen_reward_scaled).to(device) + config.gamma * chosen_v
        pred_boards = []
        targets = []
        if has_prev.any():
            pred_boards.append(sp_prev[has_prev])
            targets.append(target_prev[torch.from_numpy(has_prev).to(device)])
        if done.any():
            pred_boards.append(chosen_after[done])
            targets.append(torch.zeros(int(done.sum()), device=device))

        td_loss_value = 0.0
        value_mean = float(chosen_v.mean().item())
        if pred_boards:
            pred_np = np.concatenate(pred_boards, axis=0)
            target = torch.cat(targets).detach()
            if config.symmetry_augment:
                # Stage-2 arm only (see orbit_augment and the module docstring). The loss
                # below stays a mean, which makes the gradient the average over the orbit
                # rather than eight times the unaugmented one, so the learning rate and the
                # clip norm keep the meaning they have in the control.
                pred_np, target = orbit_augment(pred_np, target)
            pred_tokens = torch.from_numpy(pred_np.reshape(-1, 16)).to(device).long()
            v_pred = net(pred_tokens)
            loss = F.mse_loss(v_pred, target)
            (loss / config.update_every).backward()
            td_loss_value = float(loss.item())
            accum_count += 1
            if accum_count % config.update_every == 0:
                last_grad_norm = float(torch.nn.utils.clip_grad_norm_(
                    net.parameters(), config.max_grad_norm))
                optimizer.step()
                optimizer.zero_grad()
                opt_step_count += 1

        # Advance episode bookkeeping and reset terminated envs.
        ep_score += chosen_reward_raw.round().astype(np.int64)
        ep_len += 1
        sp_prev = chosen_after.copy()
        has_prev = ~done
        boards = s_next
        if done.any():
            didx = np.where(done)[0]
            for i in didx:
                recent_scores.append(int(ep_score[i]))
                recent_lens.append(int(ep_len[i]))
            fresh = env.reset(didx.size, rng)
            boards[didx] = fresh
            ep_score[didx] = 0
            ep_len[didx] = 0

        env_steps += n

        due_log = opt_step_count > 0 and opt_step_count % config.log_every == 0 and opt_step_count != last_logged_opt_step
        if due_log or env_steps >= total_env_steps:
            last_logged_opt_step = opt_step_count
            wall_time = wall_offset + (time.perf_counter() - start_wall)
            steps_per_sec = n / (time.perf_counter() - step_start)
            mean_score = float(np.mean(recent_scores)) if recent_scores else None
            mean_len = float(np.mean(recent_lens)) if recent_lens else None
            record = {
                "env_steps": env_steps,
                "wall_time": wall_time,
                "mean_score_recent_completed_games": mean_score,
                "mean_episode_length": mean_len,
                "td_loss": td_loss_value,
                "value_mean": value_mean,
                "epsilon": eps,
                "grad_norm": last_grad_norm,
            }
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()
            score_str = f"{mean_score:.1f}" if mean_score is not None else "n/a"
            print(f"{algo} seed {seed} steps {env_steps:>10} | {steps_per_sec:>8.0f} env-steps/s | "
                  f"score {score_str} | loss {td_loss_value:.4f} | V {value_mean:.3f} | eps {eps:.3f}",
                  flush=True)

        while next_ckpt and env_steps >= next_ckpt[0]:
            wall_time = wall_offset + (time.perf_counter() - start_wall)
            checkpoint.save_checkpoint(checkpoint_dir, algo, seed, env_steps, net,
                                       optimizer, config_dict, wall_time)
            next_ckpt.pop(0)
            last_latest_wall = time.perf_counter()

        if time.perf_counter() - last_latest_wall > LATEST_EVERY_SECS:
            wall_time = wall_offset + (time.perf_counter() - start_wall)
            checkpoint.save_checkpoint(checkpoint_dir, algo, seed, env_steps, net,
                                       optimizer, config_dict, wall_time,
                                       latest_only=True)
            last_latest_wall = time.perf_counter()

    checkpoint.save_checkpoint(checkpoint_dir, algo, seed, env_steps, net,
                               optimizer, config_dict,
                               wall_offset + (time.perf_counter() - start_wall))
    log_file.close()
    return net
