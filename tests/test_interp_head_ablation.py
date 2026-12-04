"""Tests for the H4 ablation-and-play machinery.

A random network plays terribly, so the scores here mean nothing. What matters is that
ablating nothing gives back exactly the unablated policy, that the ablated policy is the
same policy the frozen eval harness would run for a real checkpoint, and that the sweep
returns finite scores with confidence intervals. The seed sets are tiny on purpose: the
real sweep uses the pre-registered 200 seeds, and nothing here needs to.
"""

import numpy as np
import pytest
import torch

from rl2048 import agents
from rl2048 import checkpoint
from rl2048 import env
from rl2048.interp import head_ablation, hooks, suites
from rl2048.model import PolicyValueNet, ValueNet, TrunkConfig

CPU = torch.device("cpu")

SMALL_SEEDS = range(2000, 2005)
REFERENCE = suites.sample_board_suite(n_boards=64, seed=suites.SUITE_SEED_BASE, n_games=16)


def _net(kind, seed=0):
    torch.manual_seed(seed)
    net = (PolicyValueNet() if kind == "ppo" else ValueNet()).to(CPU)
    net.eval()
    return net


def test_ablation_seed_set_is_the_preregistered_one():
    """Seeds 2000..2199, disjoint from the 0..999 eval set."""
    seeds = list(head_ablation.ABLATION_SEEDS)
    assert seeds[0] == 2000 and seeds[-1] == 2199 and len(seeds) == 200
    assert not set(seeds) & set(range(1000))


@pytest.mark.parametrize("kind", ["ppo", "td"])
def test_empty_head_set_is_exactly_the_unablated_policy(kind):
    """Ablating nothing changes nothing, action for action, on every board."""
    net = _net(kind)
    means = hooks.compute_head_means(net, REFERENCE)
    boards = suites.sample_board_suite(n_boards=128, seed=suites.SUITE_SEED_BASE + 7, n_games=16)

    unablated = head_ablation.make_ablated_policy(net, device=CPU)
    empty = head_ablation.make_ablated_policy(net, ablations=[], head_means=means, device=CPU)
    assert np.array_equal(unablated(boards, None), empty(boards, None))

    ablated = head_ablation.make_ablated_policy(net, ablations=[(0, 0)], head_means=means,
                                                device=CPU)
    assert not np.array_equal(unablated(boards, None), ablated(boards, None))


@pytest.mark.parametrize("kind", ["ppo", "td"])
def test_ablated_policy_returns_only_legal_actions(kind):
    net = _net(kind, seed=1)
    means = hooks.compute_head_means(net, REFERENCE)
    boards = suites.sample_board_suite(n_boards=64, seed=suites.SUITE_SEED_BASE + 8, n_games=16)
    policy = head_ablation.make_ablated_policy(net, ablations=[(1, 2)], head_means=means,
                                               device=CPU)
    actions = policy(boards, None)
    legal = env.legal_moves(boards)
    assert actions.shape == (64,)
    for i in range(64):
        assert legal[i, actions[i]]


def test_unablated_policy_matches_the_frozen_eval_policy(tmp_path):
    """The H4 policy is the eval policy: same checkpoint, same actions, both algorithms.

    If these ever diverged, a head ablation would be measuring a different agent than the
    headline table does, and the drop would not mean what it says.
    """
    boards = suites.sample_board_suite(n_boards=96, seed=suites.SUITE_SEED_BASE + 9, n_games=16)

    torch.manual_seed(11)
    config = TrunkConfig()
    ppo_net = PolicyValueNet(config).to(CPU)
    ppo_net.eval()
    optimizer = torch.optim.Adam(ppo_net.parameters(), lr=1e-3)
    config_dict = {"trunk": {k: getattr(config, k) for k in config.__dataclass_fields__}}
    path = checkpoint.save_checkpoint(str(tmp_path), "ppo", 0, 100, ppo_net, optimizer,
                                      config_dict, wall_time=1.0)
    from_agents = agents.load_ppo_policy(path, device=CPU)
    from_interp = head_ablation.make_ablated_policy(ppo_net, device=CPU)
    assert np.array_equal(from_agents(boards, None), from_interp(boards, None))

    torch.manual_seed(12)
    td_net = ValueNet(config).to(CPU)
    td_net.eval()
    optimizer = torch.optim.Adam(td_net.parameters(), lr=1e-3)
    td_config = {"trunk": {k: getattr(config, k) for k in config.__dataclass_fields__},
                 "reward_scale": 128.0, "gamma": 1.0}
    td_path = checkpoint.save_checkpoint(str(tmp_path), "td", 0, 100, td_net, optimizer,
                                         td_config, wall_time=1.0)
    td_from_agents = agents.load_td_policy(td_path, device=CPU)
    td_from_interp = head_ablation.make_ablated_policy(td_net, reward_scale=128.0, gamma=1.0,
                                                       device=CPU)
    assert np.array_equal(td_from_agents(boards, None), td_from_interp(boards, None))


@pytest.mark.parametrize("kind", ["ppo", "td"])
def test_ablation_sweep_runs_and_reports_drops_with_cis(kind):
    """A small sweep end to end: finite scores, paired drops, CIs, and the significance flag."""
    net = _net(kind, seed=2)
    means = hooks.compute_head_means(net, REFERENCE)
    head_sets = [[(0, 0)], [(3, 1)], [(0, 0), (3, 1)]]
    unablated, records = head_ablation.ablation_play_strength(
        net, head_sets=head_sets, seeds=SMALL_SEEDS, head_means=means, device=CPU)

    assert unablated["n_games"] == 5
    assert np.isfinite(unablated["mean_score"])
    assert len(records) == 3
    for record in records:
        assert record["n_games"] == 5
        assert np.isfinite(record["mean_score"])
        lo, hi = record["mean_score_ci95"]
        assert np.isfinite(lo) and np.isfinite(hi) and lo <= record["mean_score"] <= hi
        drop_lo, drop_hi = record["score_drop_ci95"]
        assert np.isfinite(drop_lo) and np.isfinite(drop_hi)
        assert drop_lo <= record["score_drop"] <= drop_hi
        assert record["score_drop"] == pytest.approx(
            record["unablated_mean_score"] - record["mean_score"], rel=1e-9)
        assert isinstance(record["significant"], bool)
    assert records[2]["heads"] == [[0, 0], [3, 1]]


def test_empty_ablation_sweep_entry_scores_identically_to_unablated():
    """An empty head set must reproduce the unablated games exactly, score for score."""
    net = _net("ppo", seed=3)
    means = hooks.compute_head_means(net, REFERENCE)
    unablated, records = head_ablation.ablation_play_strength(
        net, head_sets=[[]], seeds=SMALL_SEEDS, head_means=means, device=CPU)
    assert records[0]["mean_score"] == unablated["mean_score"]
    assert records[0]["score_drop"] == 0.0
    assert records[0]["score_drop_ci95"] == [0.0, 0.0]
    assert not records[0]["significant"]


def test_default_sweep_covers_every_head():
    net = _net("td", seed=4)
    means = hooks.compute_head_means(net, REFERENCE)
    _, records = head_ablation.ablation_play_strength(
        net, seeds=range(2000, 2002), head_means=means, device=CPU)
    config = net.trunk.config
    assert len(records) == config.n_layers * config.n_heads
    assert {tuple(r["heads"][0]) for r in records} == set(hooks.all_head_pairs(net))


def test_top_k_head_sets_only_promotes_significant_heads():
    records = [
        {"heads": [[0, 0]], "score_drop": 500.0, "significant": True},
        {"heads": [[1, 1]], "score_drop": 900.0, "significant": True},
        {"heads": [[2, 2]], "score_drop": 2000.0, "significant": False},
        {"heads": [[3, 3], [0, 1]], "score_drop": 1500.0, "significant": True},
    ]
    assert head_ablation.top_k_head_sets(records, k=2) == [(1, 1), (0, 0)]


def test_ablation_from_checkpoint_reads_the_runs_own_config(tmp_path):
    torch.manual_seed(5)
    config = TrunkConfig()
    net = ValueNet(config).to(CPU)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    config_dict = {"trunk": {k: getattr(config, k) for k in config.__dataclass_fields__},
                   "reward_scale": 64.0, "gamma": 0.99}
    path = checkpoint.save_checkpoint(str(tmp_path), "td", 0, 100, net, optimizer,
                                      config_dict, wall_time=1.0)
    unablated, records = head_ablation.ablation_play_strength_from_checkpoint(
        path, head_sets=[[(0, 0)]], seeds=range(2000, 2002), device=CPU)
    assert np.isfinite(unablated["mean_score"])
    assert len(records) == 1
    assert np.isfinite(records[0]["score_drop"])
