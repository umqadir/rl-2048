"""Tests for the post-registration stage-2 symmetry-augmentation arm.

Three things can be wrong here and each is checked directly.

The training-side intervention is an alignment problem: eight images of every board, one
target each, and a batch that has to keep them paired. td.orbit_augment is checked row by row
against the group elements, and the augmented update is run end to end to show it trains and
records the flag it ran under. The control path is checked to be untouched by the flag's
existence.

The acting-side intervention is a symmetry claim: averaging the value over the orbit makes
the acting rule equivariant, so a board and its rotation must produce the same move up to the
action permutation. That is asserted on a randomly initialized net, and the raw rule is
asserted to fail it, so the test cannot pass by measuring nothing.

The orchestration is bookkeeping that can quietly invalidate a comparison: which checkpoint is
evaluated, whether both arms stand at the same env step, whether the file says so when they do
not, and whether the evaluation seeds are the fresh ones. The statistics themselves are not
retested here; they live in rl2048.stage2.tail with the shared stage-2 evaluation and have
their own tests.

Everything runs on CPU against randomly initialized networks and tiny budgets. No trained
checkpoint and no result file is needed.
"""

import importlib.util
import json
import os
from dataclasses import asdict

import numpy as np
import pytest
import torch

from rl2048 import agents
from rl2048 import checkpoint
from rl2048 import env
from rl2048 import stage2
from rl2048 import stage2_symmetry as s2
from rl2048 import symmetry
from rl2048 import td
from rl2048.model import ValueNet, TrunkConfig

CPU = torch.device("cpu")
SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")


def _load_script(name):
    """Import a numbered script by path, since scripts/ is not a package."""
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""),
                                                  os.path.join(SCRIPTS, name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SCRIPT = _load_script("14_stage2_symmetry.py")


def _playable_boards(n, seed):
    """Boards reached by random play, so they are states the policies actually face."""
    rng = np.random.Generator(np.random.PCG64(seed))
    boards = env.reset(n, rng)
    for _ in range(40):
        legal = env.legal_moves(boards)
        actions = np.where(legal.any(axis=1),
                           np.argmax(legal & (rng.random(legal.shape) > 0.5), axis=1), 0)
        actions = np.where(legal[np.arange(n), actions], actions, legal.argmax(axis=1))
        boards, _, changed = env.apply_actions(boards, actions)
        boards = env.spawn_batch(boards, rng, mask=changed)
    return boards


def _write_checkpoint(tmp_path, seed=0, algo="tdsym", steps=8_000_000):
    """A run directory holding one checkpoint of a randomly initialized value net."""
    torch.manual_seed(seed)
    net = ValueNet(TrunkConfig())
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4)
    config = td.TDConfig(symmetry_augment=True)
    path = checkpoint.save_checkpoint(str(tmp_path), algo, seed, steps, net, optimizer,
                                      asdict(config), 1.0)
    return path, net


# ------------------------------------------------------- training-side intervention

def test_orbit_augment_places_every_image_with_its_own_target():
    """Image g of board i lands at row g * K + i and carries board i's target."""
    boards = symmetry.random_boards(7, seed=3)
    target = torch.arange(7, dtype=torch.float32)
    augmented, augmented_target = td.orbit_augment(boards, target)

    k = boards.shape[0]
    assert augmented.shape == (8 * k, 4, 4)
    assert augmented_target.shape == (8 * k,)
    for g, element in enumerate(symmetry.D4_ELEMENTS):
        block = augmented[g * k:(g + 1) * k]
        assert np.array_equal(block, element.transform(boards))
        assert torch.equal(augmented_target[g * k:(g + 1) * k], target)


def test_orbit_augment_first_block_is_the_unaugmented_batch():
    """The identity is the first element, so the control's own batch is still in there."""
    boards = symmetry.random_boards(5, seed=4)
    augmented, _ = td.orbit_augment(boards, torch.zeros(5))
    assert np.array_equal(augmented[:5], boards)


def test_orbit_augment_preserves_the_multiset_of_targets_per_board():
    """Every board's target appears exactly eight times, once per image."""
    target = torch.tensor([2.0, -1.0, 5.0])
    _, augmented_target = td.orbit_augment(symmetry.random_boards(3, seed=5), target)
    values, counts = np.unique(augmented_target.numpy(), return_counts=True)
    assert sorted(values) == [-1.0, 2.0, 5.0]
    assert set(counts) == {8}


def test_symmetry_augment_flag_is_off_by_default():
    """The stage-1 recipe is the default; the arm is opt-in."""
    assert td.TDConfig().symmetry_augment is False


def test_augmented_training_runs_and_records_its_flag(tmp_path):
    """A short augmented run reaches its budget, checkpoints, and saves symmetry_augment."""
    config = td.TDConfig(n_envs=8, log_every=1, symmetry_augment=True)
    log_path = tmp_path / "log.jsonl"
    td.train(config, 32, str(tmp_path), str(log_path), seed=0, algo="tdsym")

    state = checkpoint.load_latest(str(tmp_path), "tdsym", 0, map_location=CPU)
    assert state["algo"] == "tdsym"
    assert state["config"]["symmetry_augment"] is True
    assert state["env_steps"] >= 32
    records = [json.loads(line) for line in open(log_path) if line.strip()]
    assert records and records[-1]["env_steps"] >= 32


def test_control_training_still_writes_td_runs(tmp_path):
    """With the flag off and the default algo name, nothing about the stage-1 path moved."""
    config = td.TDConfig(n_envs=8, log_every=1)
    td.train(config, 16, str(tmp_path), str(tmp_path / "log.jsonl"), seed=0)
    state = checkpoint.load_latest(str(tmp_path), "td", 0, map_location=CPU)
    assert state["algo"] == "td"
    assert state["config"]["symmetry_augment"] is False
    assert os.path.isdir(tmp_path / "td_seed0")


# --------------------------------------------------------- acting-side intervention

def test_orbit_policy_decisions_are_d4_equivariant(tmp_path):
    """Orbit averaging makes the acting rule equivariant: g(board) gives the permuted move."""
    path, _ = _write_checkpoint(tmp_path, seed=1)
    policy = s2.load_td_orbit_policy(path, device=CPU)
    boards = _playable_boards(32, seed=7)
    base = policy(boards)
    for element in symmetry.D4_ELEMENTS:
        moved = policy(element.transform(boards))
        expected = symmetry.permute_actions(base, element)
        agreement = float((moved == expected).mean())
        assert agreement == 1.0, f"{element.name} disagreed on {1 - agreement:.3f} of boards"


def test_raw_policy_decisions_are_not_d4_equivariant(tmp_path):
    """The control's acting rule fails the same check, which is what the arm is about."""
    path, _ = _write_checkpoint(tmp_path, seed=1)
    policy = agents.load_td_policy(path, device=CPU)
    boards = _playable_boards(32, seed=7)
    base = policy(boards)
    disagreements = [float((policy(e.transform(boards))
                            != symmetry.permute_actions(base, e)).mean())
                     for e in symmetry.D4_ELEMENTS if e.name != "identity"]
    assert max(disagreements) > 0.0


def test_orbit_policy_returns_legal_moves_and_flags_dead_boards(tmp_path):
    """The harness contract: a legal action when one exists, -1 when none does."""
    path, _ = _write_checkpoint(tmp_path, seed=2)
    policy = s2.load_td_orbit_policy(path, device=CPU)
    boards = _playable_boards(24, seed=8)
    dead = np.array([[1, 2, 1, 2], [2, 1, 2, 1], [1, 2, 1, 2], [2, 1, 2, 1]], dtype=np.int8)
    boards = np.concatenate([boards, dead[None]], axis=0)

    actions = policy(boards)
    legal = env.legal_moves(boards)
    assert actions[-1] == -1
    alive = legal.any(axis=1)
    assert (actions[alive] >= 0).all()
    assert legal[np.arange(boards.shape[0])[alive], actions[alive]].all()


def test_orbit_policy_matches_a_hand_computed_orbit_average(tmp_path):
    """The action value is r/scale plus the mean of V over the afterstate's eight images."""
    path, net = _write_checkpoint(tmp_path, seed=3)
    policy = s2.load_td_orbit_policy(path, device=CPU)
    boards = _playable_boards(12, seed=9)

    n = boards.shape[0]
    scale = td.TDConfig().reward_scale
    q = np.full((4, n), -np.inf)
    legal = env.legal_moves(boards)
    net.eval()
    for a in range(4):
        after, reward, _ = env.move(boards, a)
        with torch.no_grad():
            values = np.mean([net(torch.from_numpy(e.transform(after).reshape(n, 16)).long())
                              .numpy() for e in symmetry.D4_ELEMENTS], axis=0)
        q[a] = np.where(legal[:, a], reward / scale + values, -np.inf)
    assert np.array_equal(policy(boards), q.argmax(axis=0))


# ------------------------------------------------------------- evaluation seeds

def test_evaluation_uses_the_fresh_seeds_and_never_the_registered_ones():
    """Stage 2 evaluates on 3000-3999; the registered 0-999 are never touched."""
    assert stage2.EVAL_SEEDS == range(3000, 4000)
    assert not set(stage2.EVAL_SEEDS) & set(SCRIPT.REGISTERED_EVAL_SEEDS)
    assert SCRIPT.SEED_NOTE.startswith("evaluated on fresh spawn seeds 3000 to 3999")


def test_both_acting_rules_are_available_to_the_evaluator():
    """The primary rule is the shared one from rl2048.agents; the secondary is the orbit one."""
    assert SCRIPT.POLICY_LOADERS["raw"] is agents.load_td_policy
    assert SCRIPT.POLICY_LOADERS["orbit"] is s2.load_td_orbit_policy


# ----------------------------------------------------------- checkpoint bookkeeping

def test_checkpoint_selection_can_be_pinned_to_a_step(tmp_path):
    """Both arms can be evaluated at the same env step when neither has finished."""
    for steps in (100_352, 200_192):
        _write_checkpoint(tmp_path, seed=10, steps=steps)
    run_dir = str(tmp_path / "tdsym_seed10")
    assert SCRIPT.env_steps_of(SCRIPT.select_checkpoint(run_dir)) == 200_192
    assert SCRIPT.env_steps_of(SCRIPT.select_checkpoint(run_dir, at_steps=100_352)) == 100_352
    with pytest.raises(SystemExit):
        SCRIPT.select_checkpoint(run_dir, at_steps=999)


def test_common_steps_is_the_intersection_across_runs(tmp_path):
    for steps in (100_352, 200_192, 400_384):
        _write_checkpoint(tmp_path, seed=10, steps=steps)
    for steps in (100_352, 200_192):
        _write_checkpoint(tmp_path, seed=11, steps=steps)
    shared = SCRIPT.common_steps([str(tmp_path / "tdsym_seed10"), str(tmp_path / "tdsym_seed11")])
    assert shared == [100_352, 200_192]


def test_find_runs_reads_seeded_run_directories(tmp_path):
    _write_checkpoint(tmp_path, seed=10, steps=100_352)
    _write_checkpoint(tmp_path, seed=11, steps=100_352)
    os.makedirs(tmp_path / "not_a_run", exist_ok=True)
    assert [seed for seed, _ in SCRIPT.find_runs(str(tmp_path))] == [10, 11]


# ------------------------------------------------------------------ result assembly

def _run_block(arm, seed, scores, tiles, steps=stage2.BUDGET_ENV_STEPS, policy="orbit"):
    from rl2048.stage2 import tail
    return {
        "arm": arm, "seed": seed, "policy": policy, "env_steps": steps,
        "checkpoint": f"{arm}_seed{seed}/ckpt.pt",
        "tail": tail.statistics(scores, tiles),
        "metrics": {"scores": list(scores), "max_tiles": list(tiles)},
    }


def _blocks(arm, rng, steps=stage2.BUDGET_ENV_STEPS, boost=0):
    blocks = []
    for seed in (10, 11):
        scores = rng.integers(0, 20000, size=60) + boost
        tiles = np.where(scores > 10000, 2048, 1024)
        blocks.append(_run_block(arm, seed, scores, tiles, steps=steps))
    return blocks


def test_build_output_reports_pooled_and_per_seed_tail_statistics():
    rng = np.random.Generator(np.random.PCG64(1))
    out = SCRIPT.build_output("symmetry_orbit", "orbit", "/runs", _blocks("symmetry_orbit", rng))
    assert out["pooled"]["n_games"] == 120
    assert set(out["per_seed"]) == {"10", "11"}
    assert out["pooled"]["p_reach_2048"] >= 0.0
    assert "max_tile_histogram" in out["pooled"]
    assert out["eval_seeds"] == [3000, 3999]
    assert out["policy"] == "orbit"
    assert out["budget_matched_within_arm"] is True
    assert "vs_control" not in out


def test_build_output_contrasts_against_a_control_file(tmp_path):
    rng = np.random.Generator(np.random.PCG64(2))
    control = SCRIPT.build_output("control_orbit", "orbit", "/runs",
                                  _blocks("control_orbit", rng))
    control_path = tmp_path / "control_orbit_eval.json"
    control_path.write_text(json.dumps(control, default=SCRIPT._json_default))

    arm = SCRIPT.build_output("symmetry_orbit", "orbit", "/runs",
                              _blocks("symmetry_orbit", rng, boost=5000),
                              control_path=str(control_path))
    assert arm["budget_matched_against_control"] is True
    assert "budget_mismatch_warning" not in arm
    for name in ("p_reach_2048", "p_reach_4096", "p_reach_8192", "p_reach_16384",
                 "score_p90", "score_p99", "mean_score", "median_score"):
        row = arm["vs_control"][name]
        assert len(row["difference_ci95"]) == 2
        assert row["difference"] == pytest.approx(row["arm"] - row["control"])
    assert arm["vs_control"]["mean_score"]["difference"] > 0
    assert set(arm["vs_control_max_tile_bins"]) >= {"1024", "2048"}
    assert arm["control"]["arm"] == "control_orbit"


def test_build_output_flags_a_budget_mismatch_instead_of_comparing_across_it(tmp_path):
    """A contrast between runs at different env steps is not matched, and the file says so."""
    rng = np.random.Generator(np.random.PCG64(3))
    control = SCRIPT.build_output("control_orbit", "orbit", "/runs",
                                  _blocks("control_orbit", rng, steps=4_000_000))
    control_path = tmp_path / "control_orbit_eval.json"
    control_path.write_text(json.dumps(control, default=SCRIPT._json_default))

    arm = SCRIPT.build_output("symmetry_orbit", "orbit", "/runs",
                              _blocks("symmetry_orbit", rng), control_path=str(control_path))
    assert arm["budget_matched_against_control"] is False
    assert "BUDGETS NOT MATCHED" in arm["budget_mismatch_warning"]


def test_budget_note_states_the_step_count_it_was_given():
    """The disclaimer carries the budget actually evaluated, not the design's number."""
    note = SCRIPT.budget_note(3_200_000)
    assert "3,200,000 env steps" in note
    assert "budget-limited" in note
    assert "6.4 percent" in note
    assert "8,000,000 env steps" in SCRIPT.budget_note(stage2.BUDGET_ENV_STEPS)


def test_difference_lines_state_one_interval_on_the_difference():
    row = {"arm": 0.21, "control": 0.15, "difference": 0.06,
           "difference_ci95": [0.01, 0.11], "excludes_zero": True}
    line = SCRIPT.format_difference("p_reach_2048", row)
    assert "+0.0600" in line and "[+0.0100, +0.1100]" in line and "excludes zero" in line


def test_figures_are_written_for_the_arm_and_the_control(tmp_path):
    rng = np.random.Generator(np.random.PCG64(4))
    arm = SCRIPT.pooled_games(_blocks("symmetry_orbit", rng))
    control = SCRIPT.pooled_games(_blocks("control_orbit", rng))
    tile_fig = tmp_path / "tiles.png"
    ladder_fig = tmp_path / "ladder.png"
    SCRIPT.plot_max_tile_distribution("symmetry_orbit", arm, "control_orbit", control,
                                      str(tile_fig), stage2.BUDGET_ENV_STEPS)
    SCRIPT.plot_reach_ladder("symmetry_orbit", arm, "control_orbit", control,
                             str(ladder_fig), stage2.BUDGET_ENV_STEPS)
    assert tile_fig.stat().st_size > 0
    assert ladder_fig.stat().st_size > 0
