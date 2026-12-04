"""Tests for the activation-access, patching, and head-ablation machinery.

The networks here are randomly initialized, so no number any of these tests produces
means anything about 2048. What is being checked is that the mechanism does exactly what
it claims: a patch that writes back what was already there changes nothing, a patch that
transplants a whole clean run into a corrupted one reproduces the clean output, an
ablation that replaces a head with its own activations changes nothing, and an ablation
with a real reference mean does change the output. Everything runs on CPU for determinism
and speed.
"""

import numpy as np
import pytest
import torch

from rl2048 import symmetry
from rl2048.interp import hooks
from rl2048.model import PolicyValueNet, ValueNet

CPU = torch.device("cpu")


def _net(kind, seed=0):
    torch.manual_seed(seed)
    net = (PolicyValueNet() if kind == "ppo" else ValueNet()).to(CPU)
    net.eval()
    return net


def _boards(n, seed):
    return symmetry.random_boards(n, seed=seed)


def _logits(out):
    """The tensor a test compares runs on: policy logits for PPO, the value for TD."""
    return out[0] if isinstance(out, tuple) else out


@pytest.mark.parametrize("kind", ["ppo", "td"])
def test_intermediates_shapes_and_types(kind):
    net = _net(kind)
    boards = _boards(8, seed=1)
    outputs, inter = hooks.forward_with_intermediates(net, boards)
    config = net.trunk.config
    head_dim = config.d_model // config.n_heads

    if kind == "ppo":
        logits, value = outputs
        assert logits.shape == (8, 4)
        assert value.shape == (8,)
    else:
        assert outputs.shape == (8,)

    assert len(inter["residual_streams"]) == config.n_layers
    for res in inter["residual_streams"]:
        assert res.shape == (8, config.n_positions, config.d_model)
    for att in inter["attention_per_head"]:
        assert att.shape == (8, config.n_heads, config.n_positions, head_dim)

    residuals = hooks.capture_residuals(net, boards)
    assert len(residuals) == config.n_layers
    assert residuals[0].shape == (8, config.n_positions, config.d_model)


@pytest.mark.parametrize("kind", ["ppo", "td"])
def test_no_intervention_matches_plain_forward(kind):
    net = _net(kind)
    boards = _boards(8, seed=2)
    plain = _logits(net(hooks.board_tokens(boards, CPU)))
    run = _logits(hooks.run_with_interventions(net, boards))
    assert torch.equal(plain, run)


@pytest.mark.parametrize("kind", ["ppo", "td"])
def test_patching_clean_into_clean_is_a_noop(kind):
    """Writing a run's own activations back into it changes nothing at all."""
    net = _net(kind)
    boards = _boards(16, seed=3)
    clean = _logits(hooks.run_with_interventions(net, boards))
    residuals = hooks.capture_residuals(net, boards)

    patches = {layer: (None, residuals[layer]) for layer in range(net.trunk.config.n_layers)}
    patched = _logits(hooks.run_with_interventions(net, boards, patches=patches))
    assert torch.equal(clean, patched)

    # And one layer at a time, including a subset of cell positions.
    for layer in range(net.trunk.config.n_layers):
        one = {layer: (None, residuals[layer])}
        assert torch.equal(clean, _logits(hooks.run_with_interventions(net, boards, patches=one)))
        positions = [0, 5, 15]
        subset = {layer: (positions, residuals[layer][:, positions, :])}
        assert torch.equal(clean, _logits(hooks.run_with_interventions(net, boards, patches=subset)))


@pytest.mark.parametrize("kind", ["ppo", "td"])
def test_patching_all_layers_from_clean_reproduces_clean_output(kind):
    """A full transplant of the clean run into the corrupted run gives the clean output."""
    net = _net(kind)
    clean_boards = _boards(16, seed=4)
    corrupted_boards = _boards(16, seed=5)

    clean = _logits(hooks.run_with_interventions(net, clean_boards))
    corrupted = _logits(hooks.run_with_interventions(net, corrupted_boards))
    assert not torch.allclose(clean, corrupted)

    residuals = hooks.capture_residuals(net, clean_boards)
    patches = {layer: (None, residuals[layer]) for layer in range(net.trunk.config.n_layers)}
    patched = _logits(hooks.run_with_interventions(net, corrupted_boards, patches=patches))
    assert torch.equal(clean, patched)


@pytest.mark.parametrize("kind", ["ppo", "td"])
def test_patching_last_layer_alone_reproduces_clean_output(kind):
    """Only the final residual stream feeds the head, so patching it is the whole story.

    This is a property of the architecture rather than of the patching code, and it is
    what makes the per-position patching in H3 the informative granularity.
    """
    net = _net(kind)
    clean_boards = _boards(16, seed=6)
    corrupted_boards = _boards(16, seed=7)
    clean = _logits(hooks.run_with_interventions(net, clean_boards))
    residuals = hooks.capture_residuals(net, clean_boards)
    last = net.trunk.config.n_layers - 1
    patched = _logits(hooks.run_with_interventions(
        net, corrupted_boards, patches={last: (None, residuals[last])}))
    assert torch.equal(clean, patched)


@pytest.mark.parametrize("kind", ["ppo", "td"])
def test_patching_a_subset_of_positions_lands_between_the_runs(kind):
    """Patching half the cells changes the output without reproducing either run."""
    net = _net(kind)
    clean_boards = _boards(16, seed=8)
    corrupted_boards = _boards(16, seed=9)
    clean = _logits(hooks.run_with_interventions(net, clean_boards))
    corrupted = _logits(hooks.run_with_interventions(net, corrupted_boards))
    residuals = hooks.capture_residuals(net, clean_boards)

    positions = list(range(8))
    patched = _logits(hooks.run_with_interventions(
        net, corrupted_boards, patches={2: (positions, residuals[2][:, positions, :])}))
    assert not torch.allclose(patched, corrupted)
    assert not torch.allclose(patched, clean)


@pytest.mark.parametrize("kind", ["ppo", "td"])
def test_delta_adds_and_zero_delta_is_a_noop(kind):
    net = _net(kind)
    boards = _boards(16, seed=10)
    clean = _logits(hooks.run_with_interventions(net, boards))
    d_model = net.trunk.config.d_model

    zero = {1: (None, torch.zeros(d_model))}
    assert torch.equal(clean, _logits(hooks.run_with_interventions(net, boards, deltas=zero)))

    torch.manual_seed(99)
    direction = torch.randn(d_model) * 2.0
    moved = _logits(hooks.run_with_interventions(net, boards, deltas={1: (None, direction)}))
    assert not torch.allclose(clean, moved)


def test_head_means_shape_and_source():
    net = _net("ppo")
    boards = _boards(32, seed=11)
    config = net.trunk.config
    head_dim = config.d_model // config.n_heads
    means = hooks.compute_head_means(net, boards)
    assert means.shape == (config.n_layers, config.n_heads, config.n_positions, head_dim)

    # The means really are the mean of the captured per-head attention outputs.
    captured = hooks.capture_head_outputs(net, boards)
    expected = torch.stack([h.mean(dim=0) for h in captured])
    assert torch.allclose(means, expected, atol=1e-5)

    # Batching does not change them.
    chunked = hooks.compute_head_means(net, boards, batch_size=7)
    assert torch.allclose(means, chunked, atol=1e-5)


@pytest.mark.parametrize("kind", ["ppo", "td"])
def test_ablating_no_heads_is_exactly_the_unablated_run(kind):
    net = _net(kind)
    boards = _boards(16, seed=12)
    means = hooks.compute_head_means(net, boards)
    clean = _logits(hooks.run_with_interventions(net, boards))
    ablated = _logits(hooks.run_with_interventions(net, boards, ablations=[], head_means=means))
    assert torch.equal(clean, ablated)


@pytest.mark.parametrize("kind", ["ppo", "td"])
def test_mean_ablation_changes_the_output(kind):
    net = _net(kind)
    boards = _boards(32, seed=13)
    means = hooks.compute_head_means(net, boards)
    clean = _logits(hooks.run_with_interventions(net, boards))
    for layer, head in hooks.all_head_pairs(net):
        ablated = _logits(hooks.run_with_interventions(
            net, boards, ablations=[(layer, head)], head_means=means))
        assert not torch.allclose(clean, ablated), f"ablating layer {layer} head {head} did nothing"

    everything = _logits(hooks.run_with_interventions(
        net, boards, ablations=hooks.all_head_pairs(net), head_means=means))
    assert not torch.allclose(clean, everything)


def test_ablation_writes_to_the_right_head_channels():
    """Ablating a head with its own activations is a no-op, which pins the channel layout.

    The mean over a single-board reference distribution is that board's own head output,
    so if the channel slice used for head h were misaligned with the head h reported by
    the trunk, this would not come back unchanged.
    """
    net = _net("ppo")
    board = _boards(1, seed=14)
    means = hooks.compute_head_means(net, board)
    clean = _logits(hooks.run_with_interventions(net, board))
    for layer, head in hooks.all_head_pairs(net):
        same = _logits(hooks.run_with_interventions(
            net, board, ablations=[(layer, head)], head_means=means))
        assert torch.allclose(clean, same, atol=1e-6), f"layer {layer} head {head} misaligned"
    everything = _logits(hooks.run_with_interventions(
        net, board, ablations=hooks.all_head_pairs(net), head_means=means))
    assert torch.allclose(clean, everything, atol=1e-6)


def test_hooks_are_removed_after_the_context():
    """No intervention outlives its context manager, so analyses cannot leak into each other."""
    net = _net("ppo")
    boards = _boards(8, seed=15)
    clean = _logits(hooks.run_with_interventions(net, boards))
    residuals = hooks.capture_residuals(net, _boards(8, seed=16))
    hooks.run_with_interventions(net, boards, patches={0: (None, residuals[0])})
    after = _logits(hooks.run_with_interventions(net, boards))
    assert torch.equal(clean, after)
    for block in net.trunk.blocks:
        assert len(block._forward_hooks) == 0
        assert len(block.proj._forward_pre_hooks) == 0


def test_ppo_decision_adapter():
    net = _net("ppo")
    boards = _boards(64, seed=17)
    from rl2048 import env

    legal = env.legal_moves(boards)
    logit_fn = hooks.make_logit_fn(net)
    logits = logit_fn(boards)
    assert logits.shape == (64, 4)

    actions, gap = hooks.ppo_decision(logits, legal)
    for i in range(64):
        if legal[i].any():
            assert legal[i, actions[i]]
        else:
            assert actions[i] == -1
        if legal[i].sum() >= 2:
            assert gap[i] >= 0.0
        else:
            assert np.isnan(gap[i])


def test_td_decision_adapter_matches_the_eval_policy_rule():
    """The one-ply adapter picks the same actions as the acting rule in rl2048.agents."""
    from rl2048 import env

    net = _net("td", seed=2)
    boards = _boards(64, seed=18)
    value_fn = hooks.make_value_fn(net)
    actions, q = hooks.td_decision(value_fn, boards, reward_scale=128.0, gamma=1.0)
    assert q.shape == (64, 4)

    legal = env.legal_moves(boards)
    for i in range(64):
        if not legal[i].any():
            assert actions[i] == -1
            continue
        reference = []
        for a in range(4):
            nb, r, changed = env.move(boards[i][None], a)
            if not changed[0]:
                reference.append(-np.inf)
                continue
            v = float(value_fn(nb)[0])
            reference.append(r[0] / 128.0 + v)
        assert int(np.argmax(reference)) == int(actions[i])
