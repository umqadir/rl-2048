"""Cheap, fast tests for the trunk, the heads, the agents, and checkpointing.

No training happens here. The tests run on CPU for determinism and speed: trunk output
shapes and parameter count, exact zero probability on masked illegal actions, the
vectorized TD acting rule against a slow per-board reference, a checkpoint save and
load roundtrip that preserves network outputs, and the shape of the interpretability
intermediates.
"""

import numpy as np
import torch
import torch.nn.functional as F

from rl2048 import env
from rl2048 import checkpoint
from rl2048 import agents
from rl2048.model import (
    PolicyValueNet,
    ValueNet,
    TrunkConfig,
    count_params,
    NEG_INF,
)

CPU = torch.device("cpu")


def _random_boards(n, rng, max_exp=11):
    """Random exponent boards for shape and acting tests (not necessarily reachable)."""
    return rng.integers(0, max_exp + 1, size=(n, 4, 4)).astype(np.int8)


def test_trunk_forward_shapes():
    net = PolicyValueNet().to(CPU)
    boards = torch.zeros(8, 4, 4, dtype=torch.long)
    logits, value = net(boards)
    assert logits.shape == (8, 4)
    assert value.shape == (8,)

    vnet = ValueNet().to(CPU)
    v = vnet(boards)
    assert v.shape == (8,)


def test_param_count_in_range():
    pv = count_params(PolicyValueNet())
    v = count_params(ValueNet())
    # Target is roughly 0.8M for the shared trunk plus a small head.
    assert 0.7e6 < pv < 0.9e6
    assert 0.7e6 < v < 0.9e6


def test_illegal_action_probability_is_zero():
    net = PolicyValueNet().to(CPU)
    rng = np.random.Generator(np.random.PCG64(0))
    boards = _random_boards(32, rng)
    legal = env.legal_moves(boards)
    tokens = torch.from_numpy(boards.reshape(32, 16)).long()
    legal_t = torch.from_numpy(legal)
    with torch.no_grad():
        logits, _ = net(tokens)
        masked = logits.masked_fill(~legal_t, NEG_INF)
        probs = F.softmax(masked, dim=-1)
    illegal = probs[~legal_t]
    assert torch.all(illegal == 0.0)
    # Legal probabilities still form a distribution.
    assert torch.allclose(probs.sum(dim=-1), torch.ones(32), atol=1e-5)


def test_td_acting_matches_slow_reference():
    torch.manual_seed(0)
    net = ValueNet().to(CPU)
    net.eval()
    scale = 128.0
    gamma = 1.0
    rng = np.random.Generator(np.random.PCG64(1))
    boards = _random_boards(64, rng)
    n = boards.shape[0]

    # Vectorized acting rule, matching rl2048.td greedy selection.
    legal = env.legal_moves(boards)
    after_boards = np.empty((4, n, 4, 4), dtype=np.int8)
    after_reward = np.empty((4, n), dtype=np.float32)
    for a in range(4):
        nb, r, _ = env.move(boards, a)
        after_boards[a] = nb
        after_reward[a] = r
    with torch.no_grad():
        v_after = net(torch.from_numpy(after_boards.reshape(4 * n, 16)).long()).reshape(4, n)
    q = torch.from_numpy(after_reward / scale) + gamma * v_after
    q = q.masked_fill(~torch.from_numpy(legal).transpose(0, 1), float("-inf"))
    chosen_vec = q.argmax(dim=0).numpy()

    # Slow per-board reference.
    for i in range(n):
        if not legal[i].any():
            continue
        qs = []
        for a in range(4):
            nb, r, changed = env.move(boards[i][None], a)
            if not changed[0]:
                qs.append(-np.inf)
                continue
            with torch.no_grad():
                v = net(torch.from_numpy(nb.reshape(1, 16)).long()).item()
            qs.append(r[0] / scale + gamma * v)
        assert int(np.argmax(qs)) == int(chosen_vec[i])


def test_checkpoint_roundtrip_preserves_outputs(tmp_path):
    torch.manual_seed(3)
    config = TrunkConfig()
    net = PolicyValueNet(config).to(CPU)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    config_dict = {"trunk": {k: getattr(config, k) for k in config.__dataclass_fields__}}

    rng = np.random.Generator(np.random.PCG64(4))
    boards = torch.from_numpy(_random_boards(16, rng).reshape(16, 16)).long()
    with torch.no_grad():
        logits_before, value_before = net(boards)

    path = checkpoint.save_checkpoint(str(tmp_path), "ppo", 0, 12345, net, optimizer,
                                      config_dict, wall_time=1.0)

    state = checkpoint.load_checkpoint(path, map_location=CPU)
    net2 = PolicyValueNet(TrunkConfig(**state["config"]["trunk"])).to(CPU)
    net2.load_state_dict(state["model_state"])
    net2.eval()
    with torch.no_grad():
        logits_after, value_after = net2(boards)

    assert torch.allclose(logits_before, logits_after, atol=1e-6)
    assert torch.allclose(value_before, value_after, atol=1e-6)
    assert state["env_steps"] == 12345
    assert state["algo"] == "ppo"


def test_agents_td_policy_roundtrip(tmp_path):
    torch.manual_seed(5)
    config = TrunkConfig()
    net = ValueNet(config).to(CPU)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    config_dict = {
        "trunk": {k: getattr(config, k) for k in config.__dataclass_fields__},
        "reward_scale": 128.0,
        "gamma": 1.0,
    }
    path = checkpoint.save_checkpoint(str(tmp_path), "td", 0, 100, net, optimizer,
                                      config_dict, wall_time=1.0)
    policy = agents.load_td_policy(path, device=CPU)

    rng = np.random.Generator(np.random.PCG64(6))
    boards = _random_boards(16, rng)
    actions = policy(boards, rng)
    legal = env.legal_moves(boards)
    assert actions.shape == (16,)
    # Every returned action is legal, or -1 when the board has no legal move.
    for i in range(16):
        if legal[i].any():
            assert legal[i, actions[i]]
        else:
            assert actions[i] == -1


def test_agents_ppo_sampled_policy_legal_and_reproducible(tmp_path):
    """The supplementary sampled adapter picks only legal actions and is reproducible
    from the generator it is handed, matching how the frozen harness drives it."""
    torch.manual_seed(7)
    config = TrunkConfig()
    net = PolicyValueNet(config).to(CPU)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    config_dict = {"trunk": {k: getattr(config, k) for k in config.__dataclass_fields__}}
    path = checkpoint.save_checkpoint(str(tmp_path), "ppo", 0, 100, net, optimizer,
                                      config_dict, wall_time=1.0)
    policy = agents.load_ppo_sampled_policy(path, device=CPU)

    board_rng = np.random.Generator(np.random.PCG64(8))
    boards = _random_boards(64, board_rng)
    legal = env.legal_moves(boards)

    actions = policy(boards, np.random.Generator(np.random.PCG64(9)))
    assert actions.shape == (64,)
    for i in range(64):
        if legal[i].any():
            assert legal[i, actions[i]]
        else:
            assert actions[i] == -1

    # Same generator seed, same actions; the harness relies on this determinism.
    again = policy(boards, np.random.Generator(np.random.PCG64(9)))
    assert np.array_equal(actions, again)


def test_intermediates_shapes():
    config = TrunkConfig()
    net = PolicyValueNet(config).to(CPU)
    boards = torch.zeros(4, 4, 4, dtype=torch.long)
    logits, value, inter = net(boards, return_intermediates=True)
    assert logits.shape == (4, 4)
    assert value.shape == (4,)
    assert set(inter.keys()) == {"residual_streams", "attention_per_head", "final_residual", "pooled"}
    assert len(inter["residual_streams"]) == config.n_layers
    assert len(inter["attention_per_head"]) == config.n_layers
    head_dim = config.d_model // config.n_heads
    for res in inter["residual_streams"]:
        assert res.shape == (4, config.n_positions, config.d_model)
    for att in inter["attention_per_head"]:
        assert att.shape == (4, config.n_heads, config.n_positions, head_dim)
    assert inter["pooled"].shape == (4, config.d_model)
