"""Tests for the stage 2 path-patching and value-lens machinery.

The load-bearing property is exactness. Every receiver in the grammar reads the residual
stream through a pre-norm, and the final layer norm reads whatever the residual stream
accumulated, so the receivers of a head are a complete cover of the ways that head's output
can reach the value: delivering the ablation delta to all of them at once must reproduce the
ordinary whole-head mean-ablation exactly. That is asserted below rather than argued for,
and it is what makes an individual path's effect interpretable as a share of the whole.

The other checks are plumbing: the receiver grammar, hooks that come off cleanly, a lens
that equals the network when it truncates nothing, and interventions that actually change
something when they are supposed to. A random network is enough for every one of them.
"""

import numpy as np
import pytest
import torch

from rl2048 import env
from rl2048.interp import circuits, hooks, suites
from rl2048.model import PolicyValueNet, ValueNet

CPU = torch.device("cpu")

BOARDS = suites.sample_board_suite(n_boards=32, seed=suites.SUITE_SEED_BASE + 4100, n_games=16)
REFERENCE = suites.sample_board_suite(n_boards=64, seed=suites.SUITE_SEED_BASE + 4200, n_games=16)


def _net(kind, seed=0):
    torch.manual_seed(seed)
    net = (PolicyValueNet() if kind == "ppo" else ValueNet()).to(CPU)
    net.eval()
    return net


def _value(net, boards):
    out = hooks.run_with_interventions(net, boards, device=CPU)
    value = out[1] if isinstance(out, tuple) else out
    return value.detach().numpy()


def test_receiver_grammar():
    assert circuits.parse_receiver("mlp2") == {"kind": "mlp", "layer": 2}
    assert circuits.parse_receiver("readout") == {"kind": "readout"}
    assert circuits.parse_receiver("all") == {"kind": "all"}
    assert circuits.parse_receiver("attn3") == {"kind": "attn", "layer": 3, "head": None,
                                                "part": None}
    assert circuits.parse_receiver("attn1_qk")["part"] == "qk"
    assert circuits.parse_receiver("attn1h2") == {"kind": "attn", "layer": 1, "head": 2,
                                                  "part": None}
    for bad in ("mlp", "attn", "readouts", "attn1_x", "layer0"):
        with pytest.raises(ValueError):
            circuits.parse_receiver(bad)


def test_receiver_names_cover_only_what_is_downstream():
    names = circuits.receiver_names(4, 0, splits=False)
    assert names == ["mlp0", "attn1", "mlp1", "attn2", "mlp2", "attn3", "mlp3", "readout"]
    assert circuits.receiver_names(4, 3, splits=False) == ["mlp3", "readout"]
    assert "attn0" not in circuits.receiver_names(4, 0)


@pytest.mark.parametrize("kind", ["ppo", "td"])
@pytest.mark.parametrize("layer", [0, 1, 3])
def test_the_full_receiver_set_reproduces_the_whole_head_ablation(kind, layer):
    """The completeness control: every path together is the ablation, to float tolerance."""
    net = _net(kind)
    means = hooks.compute_head_means(net, REFERENCE, device=CPU)
    head = 2

    ablated = hooks.run_with_interventions(net, BOARDS, ablations=[(layer, head)],
                                           head_means=means, device=CPU)
    ablated = (ablated[1] if isinstance(ablated, tuple) else ablated).detach().numpy()

    with circuits.path_patch(net, layer, head, means,
                             circuits.receiver_names(4, layer, splits=False)):
        joint = _value(net, BOARDS)
    assert np.allclose(ablated, joint, atol=1e-4)

    with circuits.path_patch(net, layer, head, means, ["all"]):
        control = _value(net, BOARDS)
    assert np.allclose(ablated, control, atol=1e-6)


def test_a_single_path_is_not_the_whole_effect():
    net = _net("td")
    means = hooks.compute_head_means(net, REFERENCE, device=CPU)
    clean = _value(net, BOARDS)
    with circuits.path_patch(net, 0, 0, means, ["all"]):
        whole = _value(net, BOARDS)
    with circuits.path_patch(net, 0, 0, means, ["readout"]):
        direct = _value(net, BOARDS)
    assert not np.allclose(clean, direct, atol=1e-5)
    assert not np.allclose(whole, direct, atol=1e-5)


def test_query_key_and_value_splits_partition_an_attention_receiver():
    """Neither half alone is the whole attention receiver, and both differ from clean."""
    net = _net("td", seed=2)
    means = hooks.compute_head_means(net, REFERENCE, device=CPU)
    clean = _value(net, BOARDS)
    with circuits.path_patch(net, 0, 1, means, ["attn1"]):
        whole = _value(net, BOARDS)
    with circuits.path_patch(net, 0, 1, means, ["attn1_qk"]):
        qk = _value(net, BOARDS)
    with circuits.path_patch(net, 0, 1, means, ["attn1_v"]):
        value_part = _value(net, BOARDS)
    assert not np.allclose(clean, whole, atol=1e-5)
    assert not np.allclose(whole, qk, atol=1e-5)
    assert not np.allclose(whole, value_part, atol=1e-5)


def test_a_head_restricted_receiver_is_weaker_than_the_whole_layer():
    net = _net("td", seed=4)
    means = hooks.compute_head_means(net, REFERENCE, device=CPU)
    clean = _value(net, BOARDS)
    with circuits.path_patch(net, 0, 0, means, ["attn1"]):
        whole = np.abs(_value(net, BOARDS) - clean).mean()
    per_head = 0.0
    for head in range(4):
        with circuits.path_patch(net, 0, 0, means, [f"attn1h{head}"]):
            per_head = max(per_head, np.abs(_value(net, BOARDS) - clean).mean())
    assert per_head <= whole + 1e-6


def test_paths_must_be_downstream_of_their_source():
    net = _net("td")
    means = hooks.compute_head_means(net, REFERENCE, device=CPU)
    for bad in ("mlp0", "attn1"):
        with pytest.raises(ValueError):
            with circuits.path_patch(net, 2, 0, means, [bad]):
                pass
    with pytest.raises(ValueError):
        with circuits.path_patch(net, 0, 0, means, ["all", "readout"]):
            pass


def test_path_hooks_come_off():
    net = _net("td")
    means = hooks.compute_head_means(net, REFERENCE, device=CPU)
    clean = _value(net, BOARDS)
    with circuits.path_patch(net, 0, 0, means, ["attn1_qk", "mlp1", "readout"]):
        pass
    assert np.allclose(clean, _value(net, BOARDS), atol=1e-6)


@pytest.mark.parametrize("kind", ["ppo", "td"])
def test_the_lens_at_the_last_layer_is_the_network(kind):
    net = _net(kind)
    clean = _value(net, BOARDS)
    with circuits.truncate_after(net, 3):
        assert np.allclose(clean, _value(net, BOARDS), atol=1e-6)
    for layer in (-1, 0, 1, 2):
        with circuits.truncate_after(net, layer):
            assert not np.allclose(clean, _value(net, BOARDS), atol=1e-5)


def test_value_lens_table_shape_and_final_row():
    net = _net("td")
    table = circuits.value_lens_table(net, BOARDS, device=CPU)
    assert table.shape == (6, BOARDS.shape[0])
    assert np.allclose(table[-1], table[-2], atol=1e-6)


def test_lens_policy_plays_legal_moves():
    policy = circuits.make_lens_policy(_net("td", seed=5), 1, device=CPU)
    actions = policy(BOARDS, None)
    assert env.legal_moves(BOARDS)[np.arange(BOARDS.shape[0]), actions].all()


def test_mlp_means_and_ablation():
    net = _net("td")
    means = circuits.mlp_means(net, REFERENCE, device=CPU)
    assert means.shape == (4, 16, 128)
    clean = _value(net, BOARDS)
    with circuits.mlp_ablations(net, [0], means):
        assert not np.allclose(clean, _value(net, BOARDS), atol=1e-5)
    assert np.allclose(clean, _value(net, BOARDS), atol=1e-6)


def test_sublayer_ablated_policy_matches_head_ablation_when_only_attention_is_removed():
    """Removing an attention sublayer is mean-ablating its four heads, and must agree exactly."""
    from rl2048.interp import head_ablation

    net = _net("td", seed=6)
    means = hooks.compute_head_means(net, REFERENCE, device=CPU)
    by_sublayer = circuits.make_sublayer_ablated_policy(net, attn_layers=[1], head_means=means,
                                                        device=CPU)
    by_heads = head_ablation.make_ablated_policy(
        net, ablations=[(1, h) for h in range(4)], head_means=means, device=CPU)
    assert np.array_equal(by_sublayer(BOARDS, None), by_heads(BOARDS, None))


def test_cell_patch_propagation_shape_and_range():
    net = _net("td", seed=7)
    donor = np.ascontiguousarray(np.roll(BOARDS, 1, axis=0))
    records = circuits.cell_patch_propagation(net, BOARDS, donor, device=CPU)
    assert len(records) == 4 * 16
    for record in records:
        assert record["locality"].shape == (BOARDS.shape[0],)
        assert (record["locality"] >= 0).all() and (record["locality"] <= 1.0 + 1e-6).all()
        assert np.isfinite(record["readout_gain"]).all()
