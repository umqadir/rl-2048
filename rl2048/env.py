"""Vectorized numpy 2048 environment.

Board representation
--------------------
A batch of boards is an int8 array of shape (B, 4, 4) holding tile exponents:
0 is an empty cell, and a value k means a tile of face value 2**k. Exponents are
capped at 15 (tile 32768). Two tiles at the cap do not merge, because the merged
exponent (16) would exceed the representable range; in practice a real game never
reaches two 32768 tiles, so the cap only guards the table build.

Move dynamics
-------------
Every move reduces to a "slide and merge left" on each of the four rows. That row
operation is precomputed for all 65536 possible packed rows. A row is packed into
16 bits as four nibbles, column 0 in the most significant nibble:

    packed = c0 << 12 | c1 << 8 | c2 << 4 | c3

Three tables are indexed by the packed row:
  MOVED_TABLE    the packed row after sliding and merging left (uint16)
  REWARD_TABLE   merge reward, the standard 2048 score contribution, which is the
                 sum of the face values of the tiles created by merges (int32)
  CHANGED_TABLE  whether the row changed (bool)

The other three directions are obtained by reversing rows (right) or transposing
the board (up and down) around the same left operation.

Actions
-------
0 = up, 1 = down, 2 = left, 3 = right.

Spawning
--------
A new tile is 2 (exponent 1) with probability 0.9 and 4 (exponent 2) with
probability 0.1, placed uniformly at random on an empty cell. Two modes:
  - training: one shared numpy Generator, spawns vectorized across the batch;
  - eval: one Generator(PCG64(seed)) per game so a game is exactly reproducible
    from its seed.
"""

import numpy as np

CAP = 15

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3


def _build_tables():
    """Precompute the per-row move tables for all 65536 packed rows."""
    moved = np.zeros(65536, dtype=np.uint16)
    reward = np.zeros(65536, dtype=np.int32)
    changed = np.zeros(65536, dtype=bool)
    for packed in range(65536):
        row = ((packed >> 12) & 0xF, (packed >> 8) & 0xF, (packed >> 4) & 0xF, packed & 0xF)
        tiles = [x for x in row if x != 0]
        result = []
        rew = 0
        i = 0
        while i < len(tiles):
            if i + 1 < len(tiles) and tiles[i] == tiles[i + 1] and tiles[i] < CAP:
                merged = tiles[i] + 1
                result.append(merged)
                rew += 1 << merged
                i += 2
            else:
                result.append(tiles[i])
                i += 1
        result += [0] * (4 - len(result))
        packed_out = (result[0] << 12) | (result[1] << 8) | (result[2] << 4) | result[3]
        moved[packed] = packed_out
        reward[packed] = rew
        changed[packed] = packed_out != packed
    return moved, reward, changed


MOVED_TABLE, REWARD_TABLE, CHANGED_TABLE = _build_tables()


def _pack_rows(boards):
    """(B, 4, 4) int8 -> (B, 4) uint16 packed rows."""
    b = boards.astype(np.uint16)
    return (b[:, :, 0] << 12) | (b[:, :, 1] << 8) | (b[:, :, 2] << 4) | b[:, :, 3]


def _unpack_rows(packed):
    """(B, 4) uint16 packed rows -> (B, 4, 4) int8."""
    out = np.empty(packed.shape + (4,), dtype=np.int8)
    out[:, :, 0] = (packed >> 12) & 0xF
    out[:, :, 1] = (packed >> 8) & 0xF
    out[:, :, 2] = (packed >> 4) & 0xF
    out[:, :, 3] = packed & 0xF
    return out


def _move_left(boards):
    """Slide and merge every row left. Returns (new_boards, rewards, changed)."""
    packed = _pack_rows(boards)
    new_packed = MOVED_TABLE[packed]
    rewards = REWARD_TABLE[packed].sum(axis=1)
    changed = CHANGED_TABLE[packed].any(axis=1)
    return _unpack_rows(new_packed), rewards, changed


def move(boards, action):
    """Deterministic move without spawning: the afterstate.

    Returns (new_boards, rewards, changed). The input array is not modified.
    """
    if action == LEFT:
        new, rewards, changed = _move_left(boards)
    elif action == RIGHT:
        new, rewards, changed = _move_left(boards[:, :, ::-1])
        new = new[:, :, ::-1]
    elif action == UP:
        new, rewards, changed = _move_left(boards.transpose(0, 2, 1))
        new = new.transpose(0, 2, 1)
    elif action == DOWN:
        new, rewards, changed = _move_left(boards.transpose(0, 2, 1)[:, :, ::-1])
        new = new[:, :, ::-1].transpose(0, 2, 1)
    else:
        raise ValueError("action must be 0 (up), 1 (down), 2 (left), or 3 (right)")
    return np.ascontiguousarray(new), rewards, changed


def apply_actions(boards, actions):
    """Apply a per-board action. Returns (new_boards, rewards, changed).

    Boards whose action is negative (no legal move) are left unchanged with zero
    reward and changed False.
    """
    n = boards.shape[0]
    new = boards.copy()
    rewards = np.zeros(n, dtype=np.int64)
    changed = np.zeros(n, dtype=bool)
    for a in range(4):
        mask = actions == a
        if mask.any():
            nb, r, c = move(boards[mask], a)
            new[mask] = nb
            rewards[mask] = r
            changed[mask] = c
    return new, rewards, changed


def legal_moves(boards):
    """(B, 4, 4) -> (B, 4) bool. A move is legal iff it changes the board."""
    out = np.empty((boards.shape[0], 4), dtype=bool)
    for a in range(4):
        _, _, changed = move(boards, a)
        out[:, a] = changed
    return out


def spawn_batch(boards, rng, mask=None):
    """Place one random tile per board (training mode, vectorized).

    Uses a random priority per empty cell and takes the argmax, which selects an
    empty cell uniformly at random. Boards with no empty cell, or excluded by
    mask, are left unchanged. Draws are made for the whole batch so the generator
    stream stays deterministic regardless of which boards are active.
    """
    n = boards.shape[0]
    out = boards.copy()
    flat = out.reshape(n, 16)
    empty = flat == 0
    active = empty.any(axis=1)
    if mask is not None:
        active = active & mask
    priority = rng.random((n, 16))
    priority[~empty] = -1.0
    choice = priority.argmax(axis=1)
    values = np.where(rng.random(n) < 0.9, 1, 2).astype(np.int8)
    idx = np.where(active)[0]
    flat[idx, choice[idx]] = values[idx]
    return out


def spawn_single(board, rng):
    """Place one random tile on a single (4, 4) board (eval mode).

    Draws from a per-game generator, so a game is exactly reproducible from its
    seed. Returns a new board; the input is not modified.
    """
    out = board.copy()
    flat = out.reshape(16)
    empties = np.where(flat == 0)[0]
    if empties.size == 0:
        return out
    cell = empties[rng.integers(empties.size)]
    flat[cell] = 1 if rng.random() < 0.9 else 2
    return out


def reset(batch_size, rng):
    """Training reset: all-zero boards, each seeded with two spawned tiles."""
    boards = np.zeros((batch_size, 4, 4), dtype=np.int8)
    boards = spawn_batch(boards, rng)
    boards = spawn_batch(boards, rng)
    return boards


def reset_eval(seed):
    """Eval reset for one game. Returns (board, rng) where rng is the game's own
    generator, so the whole game replays exactly from the seed."""
    rng = np.random.Generator(np.random.PCG64(seed))
    board = np.zeros((4, 4), dtype=np.int8)
    board = spawn_single(board, rng)
    board = spawn_single(board, rng)
    return board, rng


def step(boards, actions, rng):
    """Training step: apply actions, spawn on boards that moved, flag terminal.

    Returns (new_boards, rewards, changed, done). done is True when the board has
    no legal move after spawning.
    """
    new, rewards, changed = apply_actions(boards, actions)
    new = spawn_batch(new, rng, mask=changed)
    done = ~legal_moves(new).any(axis=1)
    return new, rewards, changed, done
