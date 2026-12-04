"""Tests for the two PPO options that default off: a separate value trunk and value
normalization. Small trunks on CPU; a few PPO updates each."""

import json

import numpy as np
import pytest
import torch

from rl2048 import agents, checkpoint, env, ppo
from rl2048.model import (PolicyValueNet, RunningMeanStd, SplitPolicyValueNet, TrunkConfig,
                          build_ppo_net, build_ppo_net_from_config)

CPU = torch.device("cpu")
SMALL = dict(d_model=32, n_layers=1, n_heads=2, mlp_hidden=64)


def _config(**kwargs):
    return ppo.PPOConfig(n_envs=16, rollout_len=8, trunk=TrunkConfig(**SMALL), **kwargs)


def test_defaults_build_the_main_run_network():
    config = ppo.PPOConfig()
    assert config.shared_trunk is True and config.value_norm is False
    net = build_ppo_net(config.trunk, config.shared_trunk, config.value_norm)
    assert type(net) is PolicyValueNet
    assert list(net.state_dict()) == list(PolicyValueNet(config.trunk).state_dict())


def test_config_without_options_loads_as_shared_trunk():
    config_dict = {"trunk": SMALL}
    net = build_ppo_net_from_config(config_dict)
    assert type(net) is PolicyValueNet and not hasattr(net, "return_rms")


def test_split_net_value_loss_never_reaches_policy_trunk():
    torch.manual_seed(0)
    net = SplitPolicyValueNet(TrunkConfig(**SMALL))
    boards = torch.randint(0, 12, (8, 16))
    _, value = net(boards)
    value.sum().backward()
    for p in net.policy_parameters():
        assert p.grad is None or torch.count_nonzero(p.grad) == 0
    assert any(p.grad is not None and torch.count_nonzero(p.grad) > 0
               for p in net.value_parameters())


def test_split_net_logits_ignore_value_trunk():
    torch.manual_seed(0)
    net = SplitPolicyValueNet(TrunkConfig(**SMALL))
    boards = torch.randint(0, 12, (8, 16))
    logits_before, value_before = net(boards)
    with torch.no_grad():
        for p in net.value_trunk.parameters():
            p.add_(1.0)
    logits_after, value_after = net(boards)
    assert torch.equal(logits_before, logits_after)
    assert not torch.allclose(value_before, value_after)


def test_split_parameter_groups_partition_the_network():
    net = SplitPolicyValueNet(TrunkConfig(**SMALL))
    ids = [id(p) for p in net.policy_parameters() + net.value_parameters()]
    assert len(ids) == len(set(ids))
    assert set(ids) == {id(p) for p in net.parameters()}


def test_running_mean_std_matches_numpy_over_batches():
    rng = np.random.default_rng(0)
    batches = [rng.normal(5.0, 3.0, size=n) for n in (100, 37, 512)]
    rms = RunningMeanStd(eps=0.0)
    rms.count.fill_(0.0)
    for batch in batches:
        rms.update(torch.tensor(batch, dtype=torch.float32))
    allx = np.concatenate(batches)
    assert rms.mean.item() == pytest.approx(allx.mean(), rel=1e-5)
    assert rms.var.item() == pytest.approx(allx.var(), rel=1e-4)
    x = torch.tensor([0.0, 1.0, 10.0])
    assert torch.allclose(rms.denormalize(rms.normalize(x)), x, atol=1e-5)


@pytest.mark.parametrize("options", [
    dict(shared_trunk=False),
    dict(value_norm=True),
    dict(shared_trunk=False, value_norm=True),
])
def test_train_with_options_logs_saves_and_loads(tmp_path, monkeypatch, options):
    monkeypatch.setenv("RL2048_DEVICE", "cpu")
    config = _config(**options)
    log = tmp_path / "log.jsonl"
    ckpts = tmp_path / "runs"
    net = ppo.train(config, 16 * 8 * 3, str(ckpts), str(log), seed=0)
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["env_steps"] for r in records] == [128, 256, 384]
    for r in records:
        assert np.isfinite(r["value_loss"]) and np.isfinite(r["entropy"])
        if not config.shared_trunk:
            assert {"grad_norm_policy", "grad_norm_value"} <= set(r)
    state = checkpoint.load_latest(str(ckpts), "ppo", 0, map_location=CPU)
    assert state["config"]["shared_trunk"] == config.shared_trunk
    assert state["config"]["value_norm"] == config.value_norm
    if config.value_norm:
        assert state["model_state"]["return_rms.count"].item() > 1.0
        assert state["model_state"]["return_rms.var"].item() != 1.0
    path = checkpoint.run_dir(str(ckpts), "ppo", 0) + "/latest.pt"
    policy = agents.load_ppo_policy(path, device=CPU)
    boards = env.reset(4, np.random.default_rng(0))
    actions = policy(boards)
    assert actions.shape == (4,) and np.all((actions >= 0) & (actions < 4))
    assert type(net) is (PolicyValueNet if config.shared_trunk else SplitPolicyValueNet)


def test_value_norm_statistics_survive_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("RL2048_DEVICE", "cpu")
    config = _config(value_norm=True)
    ckpts, log = str(tmp_path / "runs"), str(tmp_path / "log.jsonl")
    ppo.train(config, 16 * 8 * 2, ckpts, log, seed=0)
    saved = checkpoint.load_latest(ckpts, "ppo", 0, map_location=CPU)["model_state"]
    resumed = ppo.train(config, 16 * 8 * 3, ckpts, log, seed=0, resume=True)
    # One more update merges one more batch into the statistics loaded from the checkpoint.
    assert resumed.return_rms.count.item() == pytest.approx(
        saved["return_rms.count"].item() + 16 * 8)
