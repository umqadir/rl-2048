"""Checkpoint saving, resume, and the log-spaced checkpoint schedule.

Checkpoints exist for the interpretability phase, which studies how the computation
develops over training, so they are dense early and thinner later. The schedule fires
at env steps 2**k * 1e5 (1e5, 2e5, 4e5, 8e5, ...), at every ten percent of the total
budget, and at the final step. A run keeps every checkpoint it writes, named by env
step, plus a latest.pt for resuming.

A saved checkpoint holds the model and optimizer state, the training config as a plain
dict, the env-step count, the seed, the algorithm name, and the cumulative wall time,
which is everything needed to resume a run or to rebuild the network for evaluation and
interpretability.

Every field is a tensor or a plain Python scalar, container or string, so checkpoints
load under torch.load(weights_only=True). Loading is done that way here, which means a
checkpoint file cannot execute code when it is read. Keep the payload restricted to
those types: adding a pickled object would break every load path in this module.
"""

import os
import shutil

import torch


def checkpoint_schedule(total_env_steps):
    """Sorted list of env-step thresholds at which to checkpoint.

    Combines the log-spaced 2**k * 1e5 grid (up to the budget), every ten percent of
    the budget, and the final step. Duplicates are removed.
    """
    thresholds = set()
    k = 0
    while (1 << k) * 100000 <= total_env_steps:
        thresholds.add((1 << k) * 100000)
        k += 1
    for i in range(1, 11):
        thresholds.add(int(round(i / 10 * total_env_steps)))
    thresholds.add(int(total_env_steps))
    return sorted(t for t in thresholds if t > 0)


def run_dir(checkpoint_dir, algo, seed):
    """Directory that holds one run's checkpoints: {checkpoint_dir}/{algo}_seed{seed}."""
    return os.path.join(checkpoint_dir, f"{algo}_seed{seed}")


def _atomic_save(payload, path):
    """torch.save via a temp file and os.replace, so a kill mid-write can never leave
    a truncated file at the destination path."""
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def save_checkpoint(checkpoint_dir, algo, seed, env_steps, model, optimizer,
                    config_dict, wall_time, write_latest=True, latest_only=False):
    """Write ckpt_{env_steps:012d}.pt and, by default, refresh latest.pt.

    All writes are atomic (temp file + rename), because runs on the shared machine can
    be killed at any moment by the fair-share scheduler and must always resume cleanly.
    With latest_only=True only latest.pt is refreshed, no step-named file; this is the
    cheap periodic resume point between the log-spaced science checkpoints.

    Returns the path of the file written.
    """
    directory = run_dir(checkpoint_dir, algo, seed)
    os.makedirs(directory, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": config_dict,
        "env_steps": int(env_steps),
        "seed": int(seed),
        "algo": algo,
        "wall_time": float(wall_time),
    }
    latest = os.path.join(directory, "latest.pt")
    if latest_only:
        _atomic_save(payload, latest)
        return latest
    path = os.path.join(directory, f"ckpt_{int(env_steps):012d}.pt")
    _atomic_save(payload, path)
    if write_latest:
        tmp = latest + ".tmp"
        shutil.copyfile(path, tmp)
        os.replace(tmp, latest)
    return path


def load_latest(checkpoint_dir, algo, seed, map_location=None):
    """Load the newest resumable checkpoint for a run, or None if there is none.

    Tries latest.pt first, then falls back through the step-named checkpoints newest
    first, skipping any file that fails to deserialize. The fallback exists so that a
    corrupted latest.pt (from a kill that predates the atomic-write change, or a bad
    disk) degrades to losing some progress instead of crash-looping the resume.

    Loads with weights_only=True: the payload is tensors and plain data, and a checkpoint
    may arrive from somewhere other than this machine."""
    directory = run_dir(checkpoint_dir, algo, seed)
    candidates = [os.path.join(directory, "latest.pt")]
    if os.path.isdir(directory):
        stepped = sorted((f for f in os.listdir(directory)
                          if f.startswith("ckpt_") and f.endswith(".pt")), reverse=True)
        candidates += [os.path.join(directory, f) for f in stepped]
    for path in candidates:
        if not os.path.exists(path):
            continue
        try:
            return torch.load(path, map_location=map_location, weights_only=True)
        except Exception as exc:  # truncated or corrupt file: fall through
            print(f"warning: could not load {path} ({exc}); trying older checkpoint",
                  flush=True)
    return None


def load_checkpoint(path, map_location=None):
    """Load a specific checkpoint file."""
    return torch.load(path, map_location=map_location, weights_only=True)
