"""Seeded board suites for the interpretability analyses.

The pre-registration requires the board suite to be defined before anything about the
network is looked at, so suites are generated here by playing games with a declared
policy on declared seeds and never depend on a checkpoint. The default policy is the
greedy merge baseline, which is deterministic, needs no network, and reaches boards that
actually contain merges and structure rather than the near-empty boards random play
produces. Passing an agent policy instead gives an on-policy suite, which is the right
choice when the question is what the agent does on the states it really visits.

Game seeds start at 3000, disjoint from the frozen eval set (0..999) and from the head
ablation play-strength set (2000..2199), so no interpretability result is measured on the
games that produce a headline number.

Every board in a suite is a live position with at least one legal move, which H1 needs:
a masked policy distribution over an empty support is not a distribution.
"""

import numpy as np

from .. import env
from .. import baselines

# First game seed for interp suites. Held out from every reported evaluation.
SUITE_SEED_BASE = 3000

# Game-seed ranges that are spoken for by reported numbers: the frozen eval set of 1000
# games, and the play-strength set the head ablations are scored on. Building an
# interpretability suite from any of these games would measure the network on the very
# games that produce a headline number, so sample_board_suite refuses to do it. The guard
# exists because the failure is silent: a suite built on eval seeds returns perfectly
# ordinary boards and nothing downstream looks wrong.
RESERVED_SEED_RANGES = ((0, 999), (2000, 2199))


def assert_seeds_held_out(seed, n_games):
    """Raise if game seeds [seed, seed + n_games) touch a reserved range."""
    lo, hi = seed, seed + n_games - 1
    for reserved_lo, reserved_hi in RESERVED_SEED_RANGES:
        if lo <= reserved_hi and hi >= reserved_lo:
            raise ValueError(
                f"interp suite would use game seeds {lo}..{hi}, which overlap the "
                f"reserved range {reserved_lo}..{reserved_hi}. Reserved seeds belong to "
                f"reported evaluations; pick a base at or above {SUITE_SEED_BASE}."
            )

# Offset that separates a suite's own subsampling and policy generators from its game
# seeds, so the two streams cannot accidentally coincide.
_STREAM_OFFSET = 1000000


def sample_board_suite(n_boards=512, seed=SUITE_SEED_BASE, policy=None, n_games=64,
                       max_moves=20000):
    """Play games and return a uniform subsample of the states visited, as (n_boards, 4, 4).

    States are pooled across the whole of every game and then subsampled uniformly, so
    openings do not dominate the suite just because every game has one. Games run batched
    with one spawn generator per game, matching the eval harness, so a suite is exactly
    reproducible from its seed.
    """
    if policy is None:
        policy = baselines.greedy_merge

    assert_seeds_held_out(seed, n_games)

    rngs = [np.random.Generator(np.random.PCG64(seed + i)) for i in range(n_games)]
    policy_rng = np.random.Generator(np.random.PCG64(seed + _STREAM_OFFSET))
    subsample_rng = np.random.Generator(np.random.PCG64(seed + 2 * _STREAM_OFFSET))

    boards = np.zeros((n_games, 4, 4), dtype=np.int8)
    for i in range(n_games):
        boards[i] = env.spawn_single(env.spawn_single(boards[i], rngs[i]), rngs[i])

    alive = np.ones(n_games, dtype=bool)
    pool = []
    step = 0
    while alive.any() and step < max_moves:
        live = np.where(alive)[0]
        pool.append(boards[live].copy())

        actions = policy(boards[live], policy_rng)
        new, _, changed = env.apply_actions(boards[live], actions)
        moved = live[changed]
        boards[moved] = new[changed]
        for i in moved:
            boards[i] = env.spawn_single(boards[i], rngs[i])

        # A live board whose chosen action changed nothing has no legal move left.
        alive[live[~changed]] = False
        if moved.size:
            alive[moved[~env.legal_moves(boards[moved]).any(axis=1)]] = False
        step += 1

    states = np.concatenate(pool, axis=0)
    if states.shape[0] < n_boards:
        raise ValueError(
            f"only {states.shape[0]} states visited but {n_boards} requested; "
            "raise n_games or lower n_boards"
        )
    idx = np.sort(subsample_rng.choice(states.shape[0], size=n_boards, replace=False))
    suite = np.ascontiguousarray(states[idx])
    if not env.legal_moves(suite).any(axis=1).all():
        raise AssertionError("suite contains a terminal board, which should be impossible")
    return suite
