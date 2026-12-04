"""Tests for the stage 2 attention-pattern machinery.

The patterns are recomputed from q and k rather than read out of the network, and the
pattern interventions rebuild a head's output from those patterns, so the thing that has to
be tested is that the recomputation is the operation the trunk actually performed. Two
checks carry that: the reconstruction error against the trunk's own per-head attention
output, and the "actual" intervention mode, which recomputes a head's pattern and reapplies
it and therefore must leave the network's output untouched. A random network is enough for
all of this, because none of it is a claim about a trained one.
"""

import numpy as np
import pytest
import torch

from rl2048 import env
from rl2048.interp import attention, hooks, suites
from rl2048.model import PolicyValueNet, ValueNet

CPU = torch.device("cpu")

BOARDS = suites.sample_board_suite(n_boards=32, seed=suites.SUITE_SEED_BASE + 4000, n_games=16)


def _net(kind, seed=0):
    torch.manual_seed(seed)
    net = (PolicyValueNet() if kind == "ppo" else ValueNet()).to(CPU)
    net.eval()
    return net


def _value(net, boards):
    out = hooks.run_with_interventions(net, boards, device=CPU)
    value = out[1] if isinstance(out, tuple) else out
    return value.detach().numpy()


@pytest.mark.parametrize("kind", ["ppo", "td"])
def test_patterns_are_distributions(kind):
    patterns = attention.attention_patterns(_net(kind), BOARDS, device=CPU)
    assert patterns.shape == (4, BOARDS.shape[0], 4, 16, 16)
    assert (patterns >= 0).all()
    assert np.allclose(patterns.sum(axis=-1), 1.0, atol=1e-5)


@pytest.mark.parametrize("kind", ["ppo", "td"])
def test_recomputed_patterns_reproduce_the_trunks_own_head_outputs(kind):
    """pattern @ v must be the per-head attention output the trunk reports, or nothing holds."""
    assert attention.reconstruction_error(_net(kind), BOARDS, device=CPU) < 1e-5


def test_actual_mode_is_the_unintervened_network():
    """Recomputing a head's own pattern and reapplying it may not change the output."""
    net = _net("td")
    clean = _value(net, BOARDS)
    for layer in range(4):
        for head in range(4):
            with attention.pattern_interventions(net, [(layer, head, "actual")]):
                patched = _value(net, BOARDS)
            assert np.allclose(clean, patched, atol=1e-5)


def test_replacing_a_pattern_changes_the_output():
    net = _net("td")
    clean = _value(net, BOARDS)
    for mode in ("uniform", "self", "row", "col"):
        with attention.pattern_interventions(net, [(0, 0, mode)]):
            assert not np.allclose(clean, _value(net, BOARDS), atol=1e-4)


def test_mean_mode_needs_means_and_uses_them():
    net = _net("td")
    with pytest.raises(ValueError):
        with attention.pattern_interventions(net, [(0, 0, "mean")]):
            pass
    means = attention.pattern_means(net, BOARDS, device=CPU)
    assert means.shape == (4, 4, 16, 16)
    assert torch.allclose(means.sum(dim=-1), torch.ones(4, 4, 16), atol=1e-5)
    clean = _value(net, BOARDS)
    with attention.pattern_interventions(net, [(0, 0, "mean")], means=means):
        assert not np.allclose(clean, _value(net, BOARDS), atol=1e-4)


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError):
        with attention.pattern_interventions(_net("td"), [(0, 0, "diagonal")]):
            pass


def test_hooks_are_removed_after_the_block():
    net = _net("td")
    clean = _value(net, BOARDS)
    with attention.pattern_interventions(net, [(0, 0, "uniform")]):
        pass
    assert np.allclose(clean, _value(net, BOARDS), atol=1e-6)


def test_structural_masks_say_what_they_are_named():
    masks = attention.structural_masks(BOARDS)
    n = BOARDS.shape[0]
    flat = BOARDS.reshape(n, 16)

    assert masks["self"][0].sum() == 16
    assert np.array_equal(masks["self"][0], np.eye(16, dtype=bool))
    assert masks["same_row_excluding_self"][0].sum(axis=1).tolist() == [3] * 16
    assert masks["same_col_excluding_self"][0].sum(axis=1).tolist() == [3] * 16
    assert not (masks["same_row_excluding_self"][0] & np.eye(16, dtype=bool)).any()
    assert masks["orthogonal_neighbour"][0, 0].sum() == 2       # a corner has two neighbours
    assert masks["orthogonal_neighbour"][0, 5].sum() == 4       # a centre cell has four

    for board in range(n):
        for q in range(16):
            for k in np.where(masks["merge_partner_of_query"][board, q])[0]:
                assert flat[board, q] == flat[board, k] != 0
                assert abs(q // 4 - k // 4) + abs(q % 4 - k % 4) == 1
        assert masks["max_tile_cell"][board, 0].sum() == 1
        assert np.array_equal(masks["empty_cell"][board, 0], flat[board] == 0)
        assert np.array_equal(masks["occupied_cell"][board, 0], flat[board] != 0)

    assert masks["corner_cell"][0, 0].sum() == 4
    assert masks["edge_cell"][0, 0].sum() == 8
    assert masks["center_cell"][0, 0].sum() == 4


def test_a_uniform_pattern_is_enriched_nowhere():
    """The enrichment baseline is an unweighted pattern, so an unweighted pattern scores 1."""
    n = BOARDS.shape[0]
    patterns = np.full((1, n, 1, 16, 16), 1.0 / 16.0)
    summary = attention.head_pattern_summary(patterns, BOARDS, 0, 0)
    for name, record in summary["sets"].items():
        assert abs(record["enrichment"] - 1.0) < 1e-9, name
        assert not record["enriched"], name
    assert abs(summary["entropy_nats"]["mean"] - np.log(16)) < 1e-9
    assert abs(summary["query_dependence_tv"]["mean"]) < 1e-9


def test_summary_reports_a_concentrated_head_as_concentrated():
    n = BOARDS.shape[0]
    patterns = np.zeros((1, n, 1, 16, 16))
    patterns[..., 0] = 1.0                       # every query reads cell 0 and nothing else
    summary = attention.head_pattern_summary(patterns, BOARDS, 0, 0)
    assert summary["top_key_cells"][0] == 0
    assert summary["entropy_nats"]["mean"] < 1e-9
    assert summary["sets"]["corner_cell"]["enrichment"] > 3.0
    assert summary["sets"]["corner_cell"]["enriched"]


def test_pattern_policy_plays_legal_moves():
    net = _net("td", seed=3)
    means = attention.pattern_means(net, BOARDS, device=CPU)
    policy = attention.make_pattern_policy(net, [(0, 1, "mean")], means=means, device=CPU)
    actions = policy(BOARDS, None)
    legal = env.legal_moves(BOARDS)
    assert legal[np.arange(BOARDS.shape[0]), actions].all()
