"""Throughput benchmark for the vectorized environment.

Prints single-board-move equivalents per second at several batch sizes, and the
random-play games-per-second of a full batched loop.
"""

import time

import numpy as np

from rl2048 import env
from rl2048 import baselines


def bench_moves(batch_size, iters):
    rng = np.random.Generator(np.random.PCG64(0))
    boards = env.reset(batch_size, rng)
    actions = rng.integers(0, 4, size=iters)
    # Warm up.
    env.move(boards, 2)
    start = time.perf_counter()
    for a in actions:
        env.move(boards, int(a))
    elapsed = time.perf_counter() - start
    return batch_size * iters / elapsed


def bench_random_games(n_games):
    rng = np.random.Generator(np.random.PCG64(1))
    policy_rng = np.random.Generator(np.random.PCG64(2))
    boards = env.reset(n_games, rng)
    alive = np.ones(n_games, dtype=bool)
    start = time.perf_counter()
    while alive.any():
        actions = baselines.random_legal(boards, policy_rng)
        actions[~alive] = -1
        new, _, changed = env.apply_actions(boards, actions)
        moved = alive & changed
        boards[moved] = new[moved]
        boards = env.spawn_batch(boards, rng, mask=moved)
        alive[alive & ~changed] = False
        terminal = ~env.legal_moves(boards).any(axis=1)
        alive[moved & terminal] = False
    elapsed = time.perf_counter() - start
    return n_games / elapsed


def main():
    print("Single-board-move equivalents per second (afterstate move, one direction):")
    for batch_size, iters in [(1, 200000), (64, 20000), (1024, 5000), (4096, 2000)]:
        rate = bench_moves(batch_size, iters)
        print(f"  batch {batch_size:>5}: {rate:>14,.0f} moves/sec")

    print()
    n_games = 2048
    rate = bench_random_games(n_games)
    print(f"Random-play games per second (batch {n_games}, to termination): {rate:,.1f}")


if __name__ == "__main__":
    main()
