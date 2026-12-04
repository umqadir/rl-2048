"""Expectimax search over a pluggable leaf evaluator (stage 2, post-registration).

Stage 1 measured two things it could not separate. The learned afterstate value ran
greedily at one ply and scored 30,026 pooled; a handcrafted board heuristic ran inside
depth-3 expectimax and scored 38,357. Neither number says how much of the gap is the
evaluator and how much is the search. This module runs the same expectimax with either
evaluator at a fixed depth, so the evaluator is the only thing that varies.

Nothing here changes stage 1. `rl2048/heuristic.py` is imported unchanged, and the
handcrafted policy built below calls `heuristic.choose_action` exactly as
`rl2048/baselines.py` does, so the handcrafted arm is the frozen baseline search played
on a different seed set.

Depth convention
----------------
Depth d means d move plies for both evaluators. The leaf sits in a different place in
the two trees because the two evaluators are defined on different objects. The
handcrafted heuristic scores a full board, so the frozen search evaluates it after the
d-th move and the spawn that follows: d move plies and d chance layers. The learned
network is an afterstate value function, trained on the board after a move and before
the spawn (`rl2048/td.py`), so this search evaluates it at the d-th afterstate: d move
plies and d - 1 chance layers. Feeding the network post-spawn boards would query it off
the distribution it was trained on.

At equal d the handcrafted search therefore expands one more expectation layer than the
learned search. That asymmetry is a property of the two evaluators, not a knob, and it
runs in the handcrafted arm's favour. Both tree sizes are counted by the node counters
at the bottom of this module so the comparison can be read against its compute.

Backing up rewards
------------------
The learned search accumulates merge rewards along the path, because V is trained as the
expected future reward after an afterstate in units of the training reward scale:

    V(ap_m) = rw_(m+1) / scale + gamma * V(ap_(m+1))

Writing Q(s, k) for the value of state s under k further move plies and U(ap, j) for the
value of afterstate ap under j further plies,

    Q(s, k) = max over legal a of [ r_a / scale + gamma * U(ap_a, k - 1) ]
    Q(s, k) = 0 when s has no legal move
    U(ap, j) = V(ap) when j == 0, else the spawn-weighted mean of Q(child, j)

At d = 1 this is r / scale + gamma * V(afterstate), which is the stage-1 greedy rule in
`rl2048.agents.load_td_policy`. The frozen handcrafted search does not accumulate
rewards; its leaf heuristic is the whole evaluation.

Batching
--------
A neural leaf evaluator is about three orders of magnitude more expensive per leaf than
the numba heuristic, so the tree is expanded breadth first as numpy arrays over the whole
batch of live games and the network sees one flat batch per ply. Identical boards inside
a ply are collapsed before they are expanded and their values are scattered back, which
is exact memoization and changes no value; the collapse ratio is recorded.
"""

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from . import checkpoint
from . import env
from . import heuristic
from .model import ValueNet, TrunkConfig, get_device

# Boards per network forward. Throughput on the M4 GPU peaks well below the batch sizes
# the deeper trees produce, and very large batches run the device out of memory, so the
# flat leaf batch is fed through in chunks of this size.
DEFAULT_CHUNK = 8192


@dataclass
class SearchStats:
    """Compute actually spent, accumulated over an evaluation run."""

    decisions: int = 0            # root boards a move was chosen for
    batches: int = 0              # calls to the policy (one per harness step)
    leaf_evaluations: int = 0     # evaluator calls after duplicate collapsing
    leaf_boards_expanded: int = 0 # evaluator calls the tree asks for, before collapsing
    states_expanded: int = 0      # interior states whose moves were generated, after collapsing
    wall_seconds: float = 0.0
    sampled_boards: list = field(default_factory=list)

    def reset(self):
        """Zero the counters, used after a warm-up call so JIT and kernel compilation
        time does not land in the measured cost per move."""
        self.decisions = 0
        self.batches = 0
        self.leaf_evaluations = 0
        self.leaf_boards_expanded = 0
        self.states_expanded = 0
        self.wall_seconds = 0.0
        self.sampled_boards = []

    def as_dict(self):
        per_move = (lambda x: x / self.decisions if self.decisions else 0.0)
        return {
            "decisions": self.decisions,
            "batches": self.batches,
            "leaf_evaluations": self.leaf_evaluations,
            "leaf_boards_expanded": self.leaf_boards_expanded,
            "states_expanded": self.states_expanded,
            "wall_seconds": self.wall_seconds,
            "leaf_evaluations_per_move": per_move(self.leaf_evaluations),
            "duplicate_collapse_ratio": (self.leaf_boards_expanded / self.leaf_evaluations
                                         if self.leaf_evaluations else 1.0),
            "seconds_per_move": per_move(self.wall_seconds),
            "milliseconds_per_move": 1000.0 * per_move(self.wall_seconds),
        }


@dataclass
class SearchContext:
    """Everything the recursion needs that is fixed for a run."""

    evaluator: object          # f(boards (N,4,4) int8) -> (N,) float32 afterstate values
    scale: float
    gamma: float
    stats: SearchStats
    dedup: bool = True


def pack_keys(states):
    """(N, 4, 4) int8 exponent boards -> (N,) uint64, one nibble per cell.

    Used only to find identical boards inside a ply. The packing order is irrelevant as
    long as it is injective, which it is: exponents are capped at 15 by the environment.
    """
    flat = states.reshape(states.shape[0], 16).astype(np.uint64)
    key = np.zeros(states.shape[0], dtype=np.uint64)
    for i in range(16):
        key |= flat[:, i] << np.uint64(4 * i)
    return key


def spawn_children(afterstates):
    """Full chance expansion of a batch of afterstates.

    Returns (children, parent, prob): every empty cell of every afterstate yields a 2 tile
    with weight 0.9 / n_empty and a 4 tile with weight 0.1 / n_empty, matching the spawn
    distribution in rl2048/env.py and the chance node in rl2048/heuristic.py. An afterstate
    with no empty cell yields itself with weight 1, which is the convention the frozen
    search uses (`_expect_value` falls through to `_max_value` on the same board).
    """
    m = afterstates.shape[0]
    flat = afterstates.reshape(m, 16)
    empty = flat == 0
    n_empty = empty.sum(axis=1)
    rows, cols = np.nonzero(empty)

    parent = np.concatenate([rows, rows])
    cell = np.concatenate([cols, cols])
    value = np.concatenate([np.full(rows.size, 1, dtype=np.int8),
                            np.full(rows.size, 2, dtype=np.int8)])
    prob = np.concatenate([0.9 / n_empty[rows], 0.1 / n_empty[rows]]).astype(np.float64)

    children = flat[parent].copy()
    children[np.arange(parent.size), cell] = value

    full = np.nonzero(n_empty == 0)[0]
    if full.size:
        children = np.concatenate([children, flat[full]])
        parent = np.concatenate([parent, full])
        prob = np.concatenate([prob, np.ones(full.size, dtype=np.float64)])

    return children.reshape(-1, 4, 4), parent, prob


def action_values(states, depth, ctx):
    """Q(s, depth) per action for a batch of states.

    Returns (values, legal): values is (K, 4) float32 in training reward units with
    -inf where the move is illegal, legal is (K, 4) bool.
    """
    k = states.shape[0]
    after = np.empty((4, k, 4, 4), dtype=np.int8)
    reward = np.empty((4, k), dtype=np.float32)
    changed = np.empty((4, k), dtype=bool)
    for a in range(4):
        nb, r, c = env.move(states, a)
        after[a] = nb
        reward[a] = r
        changed[a] = c

    legal = np.ascontiguousarray(changed.T)
    state_idx, action_idx = np.nonzero(legal)
    flat_after = after[action_idx, state_idx]
    flat_reward = reward[action_idx, state_idx]

    if depth == 1:
        leaf = ctx.evaluator(flat_after)
    else:
        leaf = _afterstate_values(flat_after, depth - 1, ctx)

    values = np.full((k, 4), -np.inf, dtype=np.float32)
    values[state_idx, action_idx] = flat_reward / np.float32(ctx.scale) + np.float32(ctx.gamma) * leaf
    return values, legal


def _afterstate_values(afterstates, j, ctx):
    """U(ap, j) for j >= 1: the spawn-weighted mean of the children's state values."""
    children, parent, prob = spawn_children(afterstates)
    values = state_values(children, j, ctx)
    total = np.bincount(parent, weights=prob * values.astype(np.float64),
                        minlength=afterstates.shape[0])
    return total.astype(np.float32)


def state_values(states, depth, ctx):
    """Q(s, depth) for a batch of states. Terminal states are worth 0."""
    if states.shape[0] == 0:
        return np.zeros(0, dtype=np.float32)
    if ctx.dedup:
        keys = pack_keys(states)
        unique, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
        if unique.size < keys.size:
            return _state_values_impl(states[first], depth, ctx)[inverse]
    return _state_values_impl(states, depth, ctx)


def _state_values_impl(states, depth, ctx):
    ctx.stats.states_expanded += states.shape[0]
    values, legal = action_values(states, depth, ctx)
    best = values.max(axis=1)
    best[~legal.any(axis=1)] = 0.0
    return best


class LearnedLeafEvaluator:
    """V(afterstate) from a trained afterstate network, batched in chunks.

    Boards go in as (N, 4, 4) int8 and float32 values come back as (N,). Duplicate boards
    inside one call are collapsed before the forward pass; the network is a function, so
    this changes nothing but the amount of arithmetic.
    """

    def __init__(self, net, device, chunk=DEFAULT_CHUNK, dedup=True, stats=None):
        self.net = net
        self.device = device
        self.chunk = chunk
        self.dedup = dedup
        self.stats = stats or SearchStats()

    def _forward(self, boards):
        out = np.empty(boards.shape[0], dtype=np.float32)
        flat = boards.reshape(boards.shape[0], 16)
        for start in range(0, flat.shape[0], self.chunk):
            block = flat[start:start + self.chunk]
            tokens = torch.from_numpy(np.ascontiguousarray(block)).to(self.device).long()
            with torch.no_grad():
                values = self.net(tokens)
            out[start:start + block.shape[0]] = values.to("cpu").numpy()
        return out

    def __call__(self, boards):
        if boards.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)
        self.stats.leaf_boards_expanded += boards.shape[0]
        if self.dedup:
            keys = pack_keys(boards)
            unique, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
            if unique.size < keys.size:
                self.stats.leaf_evaluations += unique.size
                return self._forward(boards[first])[inverse]
        self.stats.leaf_evaluations += boards.shape[0]
        return self._forward(boards)


def load_value_net(checkpoint_path, device=None):
    """The trained afterstate network, its reward scale and its gamma, from a checkpoint."""
    device = device or get_device()
    state = checkpoint.load_checkpoint(checkpoint_path, map_location=device)
    net = ValueNet(TrunkConfig(**state["config"]["trunk"])).to(device)
    net.load_state_dict(state["model_state"])
    net.eval()
    return net, float(state["config"]["reward_scale"]), float(state["config"].get("gamma", 1.0))


def _sampler(stats, sample_every, max_samples, seed):
    """Reservoir of root boards for the node counters, at a fixed subsample rate."""
    rng = np.random.Generator(np.random.PCG64(seed))

    def take(boards):
        if sample_every <= 0 or len(stats.sampled_boards) >= max_samples:
            return
        if stats.batches % sample_every:
            return
        stats.sampled_boards.append(boards[rng.integers(boards.shape[0])].copy())

    return take


def make_learned_policy(net, depth, scale, gamma, device, chunk=DEFAULT_CHUNK,
                        dedup=True, stats=None, sample_every=0, max_samples=200,
                        sample_seed=20481):
    """Eval policy: expectimax to `depth` move plies with the network as leaf evaluator.

    Signature matches every other policy in this repository, f(boards, rng) -> actions,
    so it plays through the frozen harness in rl2048/evaluate.py unchanged.
    """
    stats = stats or SearchStats()
    evaluator = LearnedLeafEvaluator(net, device, chunk=chunk, dedup=dedup, stats=stats)
    ctx = SearchContext(evaluator=evaluator, scale=scale, gamma=gamma, stats=stats, dedup=dedup)
    take_sample = _sampler(stats, sample_every, max_samples, sample_seed)

    def policy(boards, rng=None):
        start = time.perf_counter()
        take_sample(boards)
        stats.batches += 1
        stats.decisions += boards.shape[0]
        stats.states_expanded += boards.shape[0]
        values, legal = action_values(boards, depth, ctx)
        actions = values.argmax(axis=1).astype(np.int64)
        actions[~legal.any(axis=1)] = -1
        stats.wall_seconds += time.perf_counter() - start
        return actions

    policy.stats = stats
    return policy


def make_handcrafted_policy(depth, stats=None, sample_every=0, max_samples=200,
                            sample_seed=20481):
    """Eval policy: the frozen expectimax search of rl2048/heuristic.py at `depth`.

    Identical to rl2048.baselines.expectimax_d2 / expectimax_d3 for those depths; the
    depth is a parameter here only so depth 1 can be run as well, and the timing and
    node-count instrumentation is attached.
    """
    stats = stats or SearchStats()
    take_sample = _sampler(stats, sample_every, max_samples, sample_seed)

    def policy(boards, rng=None):
        start = time.perf_counter()
        take_sample(boards)
        stats.batches += 1
        stats.decisions += boards.shape[0]
        actions = np.empty(boards.shape[0], dtype=np.int64)
        for i in range(boards.shape[0]):
            actions[i] = heuristic.choose_action(heuristic.board_to_bitboard(boards[i]), depth)
        stats.wall_seconds += time.perf_counter() - start
        return actions

    policy.stats = stats
    return policy


# --------------------------------------------------------------------------------------
# Node counters.
#
# These walk the two tree shapes without evaluating anything, so a decision's compute can
# be stated in nodes as well as in seconds. They are plain Python over the njit bitboard
# primitives and are meant for a subsample of positions, not for every move.
# --------------------------------------------------------------------------------------

def _nibble(b, i):
    return (int(b) >> (4 * i)) & 0xF


def _spawned(b, cell, value):
    return np.uint64(int(b) | (value << (4 * cell)))


def _hc_max(b, depth):
    """Counts under rl2048.heuristic._max_value."""
    if depth == 0:
        return 0, 0, 1
    max_nodes, chance_nodes, leaves = 1, 0, 0
    found = False
    for a in range(4):
        nb, changed = heuristic.apply_move(b, a)
        if not changed:
            continue
        found = True
        m, c, l = _hc_expect(nb, depth)
        max_nodes += m
        chance_nodes += c
        leaves += l
    if not found:
        return 0, 0, 1
    return max_nodes, chance_nodes, leaves


def _hc_expect(b, depth):
    """Counts under rl2048.heuristic._expect_value."""
    max_nodes, chance_nodes, leaves = 0, 1, 0
    empties = [i for i in range(16) if _nibble(b, i) == 0]
    if not empties:
        m, c, l = _hc_max(b, depth - 1)
        return m, chance_nodes + c, l
    for cell in empties:
        for value in (1, 2):
            m, c, l = _hc_max(_spawned(b, cell, value), depth - 1)
            max_nodes += m
            chance_nodes += c
            leaves += l
    return max_nodes, chance_nodes, leaves


def handcrafted_node_counts(bitboard, depth):
    """(max nodes, chance nodes, leaf evaluations) for the frozen search on one board."""
    max_nodes, chance_nodes, leaves = 1, 0, 0
    found = False
    for a in range(4):
        nb, changed = heuristic.apply_move(bitboard, a)
        if not changed:
            continue
        found = True
        m, c, l = _hc_expect(nb, depth)
        max_nodes += m
        chance_nodes += c
        leaves += l
    if not found:
        return 0, 0, 0
    return max_nodes, chance_nodes, leaves


def _learned_state(b, k):
    """Counts under Q(s, k) of the learned search."""
    max_nodes, chance_nodes, leaves = 1, 0, 0
    found = False
    for a in range(4):
        nb, changed = heuristic.apply_move(b, a)
        if not changed:
            continue
        found = True
        if k == 1:
            leaves += 1
            continue
        chance_nodes += 1
        empties = [i for i in range(16) if _nibble(nb, i) == 0]
        if not empties:
            m, c, l = _learned_state(nb, k - 1)
            max_nodes += m
            chance_nodes += c
            leaves += l
            continue
        for cell in empties:
            for value in (1, 2):
                m, c, l = _learned_state(_spawned(nb, cell, value), k - 1)
                max_nodes += m
                chance_nodes += c
                leaves += l
    if not found:
        return 0, 0, 0
    return max_nodes, chance_nodes, leaves


def learned_node_counts(bitboard, depth):
    """(max nodes, chance nodes, leaf evaluations) for the learned search on one board."""
    return _learned_state(bitboard, depth)


def node_counts_over_boards(boards, depth, kind):
    """Mean node counts over a list of (4, 4) boards, for either tree shape."""
    counter = {"handcrafted": handcrafted_node_counts, "learned": learned_node_counts}[kind]
    totals = np.zeros(3, dtype=np.float64)
    counted = 0
    for board in boards:
        counts = counter(heuristic.board_to_bitboard(np.asarray(board, dtype=np.int8)), depth)
        if counts == (0, 0, 0):
            continue
        totals += counts
        counted += 1
    if not counted:
        return {"boards": 0}
    mean = totals / counted
    return {
        "boards": counted,
        "max_nodes_per_move": float(mean[0]),
        "chance_nodes_per_move": float(mean[1]),
        "leaf_evaluations_per_move": float(mean[2]),
    }
