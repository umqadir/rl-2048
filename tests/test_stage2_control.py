"""Tests for the stage-2 control arm and the shared stage-2 evaluation script.

Three claims are worth testing here, because getting any of them wrong would produce a
number that looks fine and is not.

First, the control arm has to be the registered recipe. Stage 2 adds arms that modify
rl2048.td, so the control's guard is not "the code is unchanged" but "these are the
registered hyperparameter values", pinned literally below. If a stage-2 arm changes a
TDConfig default, the control's numbers stop being a matched-budget version of stage 1 and
these tests fail.

Second, no stage-2 number may come from the registered evaluation seeds. The seeds the
evaluation script actually hands the frozen harness are checked, not just the constant that
names them: a correct constant that nothing uses proves nothing.

Third, every arm must be evaluated by the same code, or a contrast measures the evaluation
as well as the intervention. The evaluation script is checked to be playing the frozen
harness and reducing with the shared rl2048.stage2.tail module rather than a local copy.

The statistics and the difference bootstrap themselves are tested in
tests/test_stage2_tail.py, which owns rl2048.stage2.tail; what is tested here is only
that this script uses them and reports one interval on the difference.
"""

import importlib.util
import json
import os
from dataclasses import asdict

import numpy as np
import pytest

from rl2048 import evaluate
from rl2048 import stage2
from rl2048 import td
from rl2048.stage2 import tail

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")

# The registered stage-1 TD hyperparameters. Pinned here rather than read back from TDConfig
# so that a stage-2 arm changing a default cannot silently change what the control runs.
REGISTERED_TD_HYPERPARAMETERS = {
    "n_envs": 512,
    "lr": 1e-4,
    "gamma": 1.0,
    "reward_scale": 128.0,
    "eps_start": 0.10,
    "eps_end": 0.0,
    "eps_fraction": 0.5,
    "max_grad_norm": 0.5,
    "update_every": 1,
}


def _load_script(name):
    """Import a numbered script by path, since scripts/ is not a package."""
    spec = importlib.util.spec_from_file_location(
        os.path.splitext(name)[0].replace(".", "_"), os.path.join(SCRIPTS, name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def train_script():
    return _load_script("13_stage2_control_train.py")


@pytest.fixture(scope="module")
def eval_script():
    return _load_script("15_stage2_tail_eval.py")


# ---------------------------------------------------------------- the control arm is the recipe

def test_control_config_is_the_registered_recipe(train_script):
    config = train_script.control_config()
    for name, value in REGISTERED_TD_HYPERPARAMETERS.items():
        assert getattr(config, name) == value, f"the control arm changed {name}"


def test_control_runs_without_symmetry_augmentation(train_script):
    # The stage-2 symmetry arm adds an opt-in flag to TDConfig. The control must not inherit it.
    assert getattr(train_script.control_config(), "symmetry_augment", False) is False


def test_control_config_is_the_module_default_unmodified(train_script):
    assert asdict(train_script.control_config()) == asdict(td.TDConfig())


def test_budget_is_the_shared_stage2_budget_and_lands_on_the_counter_exactly(train_script):
    config = train_script.control_config()
    assert train_script.STAGE2_BUDGET == stage2.BUDGET_ENV_STEPS == 8_000_000
    assert train_script.STAGE2_BUDGET % config.n_envs == 0
    assert train_script.STAGE2_BUDGET // config.n_envs == 15_625


def test_budget_is_a_stated_fraction_of_the_registered_budget(train_script):
    assert train_script.STAGE1_BUDGET == stage2.STAGE1_BUDGET_ENV_STEPS == 50_000_000
    assert train_script.STAGE2_BUDGET / train_script.STAGE1_BUDGET == pytest.approx(0.16)


def test_epsilon_anneals_to_zero_over_the_first_half_of_the_budget(train_script):
    config = train_script.control_config()
    budget = train_script.STAGE2_BUDGET
    assert td._epsilon(config, 0, budget) == pytest.approx(0.10)
    assert td._epsilon(config, 2_000_000, budget) == pytest.approx(0.05)
    assert td._epsilon(config, 4_000_000, budget) == pytest.approx(0.0)
    assert td._epsilon(config, budget, budget) == pytest.approx(0.0)


def test_training_seeds_are_disjoint_from_the_stage1_training_seeds(train_script):
    assert train_script.STAGE2_TRAIN_SEEDS == (10, 11)
    assert set(train_script.STAGE2_TRAIN_SEEDS).isdisjoint({0, 1, 2})


def test_control_writes_its_training_log_under_results_stage2(train_script):
    path = train_script.log_path_for(10)
    assert path.endswith(os.path.join("results", "stage2", "train_logs",
                                      "td_control_seed10.jsonl"))


def test_a_budget_that_would_overshoot_the_counter_is_refused(train_script, monkeypatch):
    config = train_script.control_config()
    assert (config.n_envs * 3 + 1) % config.n_envs != 0
    monkeypatch.setattr("sys.argv", ["prog", "--seed", "10", "--steps",
                                     str(config.n_envs * 3 + 1)])
    with pytest.raises(SystemExit):
        train_script.main()


# ---------------------------------------------------------------- the evaluation seeds are fresh

def test_stage2_eval_seeds_are_fresh_and_disjoint_from_the_registered_set(eval_script):
    assert list(stage2.EVAL_SEEDS) == list(range(3000, 4000))
    assert set(stage2.EVAL_SEEDS).isdisjoint(set(eval_script.REGISTERED_EVAL_SEEDS))
    assert list(eval_script.REGISTERED_EVAL_SEEDS) == list(range(1000))


def test_evaluation_plays_the_frozen_harness_on_the_fresh_seeds(eval_script, monkeypatch):
    """The seeds the harness is actually played on, not the constant that names them."""
    seen = {}

    def fake_evaluate(policy, seeds=None, **kwargs):
        seen["seeds"] = list(seeds)
        seen["policy"] = policy
        return {"scores": [0], "max_tiles": [0]}

    monkeypatch.setattr(eval_script.agents, "load_td_policy",
                        lambda path, device=None: "greedy-one-ply-td-policy")
    monkeypatch.setattr(eval_script.evaluate, "evaluate", fake_evaluate)
    eval_script.evaluate_run("unused.pt", device="cpu")

    assert seen["seeds"] == list(range(3000, 4000))
    assert set(seen["seeds"]).isdisjoint(set(range(1000)))
    assert seen["policy"] == "greedy-one-ply-td-policy"


def test_seed_and_budget_notes_state_both_facts(eval_script):
    assert "3000 to 3999" in eval_script.SEED_NOTE
    assert "never the registered 0 to 999" in eval_script.SEED_NOTE
    assert "budget-limited" in eval_script.BUDGET_NOTE
    assert "8,000,000" in eval_script.BUDGET_NOTE and "16%" in eval_script.BUDGET_NOTE


# ---------------------------------------------------------------- one evaluation path for all arms

def test_every_arm_is_reduced_by_the_shared_tail_module(eval_script):
    assert eval_script.tail is tail
    assert eval_script.stage2 is stage2


def test_runs_are_found_and_the_final_checkpoint_is_the_one_read(eval_script, tmp_path):
    for seed, steps in ((10, (100_352, 3_200_000, 8_000_000)), (11, (8_000_000,))):
        directory = tmp_path / f"td_seed{seed}"
        directory.mkdir()
        (directory / "latest.pt").write_text("")
        for step in steps:
            (directory / f"ckpt_{step:012d}.pt").write_text("")
    (tmp_path / "not_a_run").mkdir()
    (tmp_path / "td_seed12").mkdir()  # no checkpoints yet

    runs = eval_script.find_runs(str(tmp_path))
    assert [seed for seed, _ in runs] == [10, 11]
    for _, checkpoints in runs:
        assert eval_script.env_steps_of(sorted(checkpoints)[-1]) == 8_000_000


def test_pooling_concatenates_seeds_in_seed_order(eval_script):
    blocks = [{"seed": 11, "metrics": {"scores": [3, 4], "max_tiles": [2048, 4096]}},
              {"seed": 10, "metrics": {"scores": [1, 2], "max_tiles": [512, 1024]}}]
    scores, tiles = eval_script.pooled_games(blocks)
    assert list(scores) == [1, 2, 3, 4]
    assert list(tiles) == [512, 1024, 2048, 4096]


# ---------------------------------------------------------------- comparisons carry one interval

def test_max_tile_bin_contrast_recovers_a_known_shift(eval_script):
    control = np.array([1024] * 900 + [2048] * 100)
    arm = np.array([1024] * 800 + [2048] * 200)
    rows = eval_script.histogram_contrast(arm, control)

    assert set(rows) == {"1024", "2048"}
    assert rows["2048"]["arm"] == pytest.approx(0.20)
    assert rows["2048"]["control"] == pytest.approx(0.10)
    assert rows["2048"]["difference"] == pytest.approx(0.10)
    lo, hi = rows["2048"]["difference_ci95"]
    assert lo > 0 and hi > lo and rows["2048"]["excludes_zero"]
    # One interval, on the difference. No single-arm interval is reported anywhere in the row.
    assert set(rows["2048"]) == {"arm", "control", "difference", "difference_ci95",
                                 "excludes_zero"}


def test_identical_arms_give_a_max_tile_contrast_covering_zero(eval_script):
    tiles = np.array([512] * 400 + [1024] * 400 + [2048] * 200)
    for row in eval_script.histogram_contrast(tiles, tiles).values():
        assert row["difference"] == pytest.approx(0.0)
        lo, hi = row["difference_ci95"]
        assert lo <= 0 <= hi
        assert not row["excludes_zero"]


def test_difference_line_states_the_difference_and_its_interval(eval_script):
    row = {"arm": 0.2, "control": 0.1, "difference": 0.1,
           "difference_ci95": [0.02, 0.18], "excludes_zero": True}
    line = eval_script.format_difference("p_reach_2048", row)
    assert "+0.1000" in line and "[+0.0200, +0.1800]" in line and "excludes zero" in line


def test_a_contrast_against_a_control_file_reads_the_control_games(eval_script, tmp_path):
    """The control json this script writes is the control json it can read back."""
    control = {
        "arm": "control",
        "runs": {"control_seed10": {"seed": 10,
                                    "metrics": {"scores": [100.0, 200.0],
                                                "max_tiles": [1024, 2048]}},
                 "control_seed11": {"seed": 11,
                                    "metrics": {"scores": [300.0], "max_tiles": [512]}}},
        "per_seed": {},
    }
    path = tmp_path / "control_eval.json"
    path.write_text(json.dumps(control))

    scores, tiles = eval_script.pooled_games(list(json.loads(path.read_text())["runs"].values()))
    assert list(scores) == [100.0, 200.0, 300.0]
    assert list(tiles) == [1024, 2048, 512]

    rows = tail.contrast(scores, tiles, scores, tiles, resamples=200)
    assert rows["p_reach_2048"]["difference"] == pytest.approx(0.0)
    assert rows["bootstrap"]["seed"] == evaluate.BOOTSTRAP_SEED


# ---------------------------------------------------------------- the control is the recipe, early

@pytest.fixture(scope="module")
def curve_script():
    return _load_script("16_stage2_control_curve.py")


def test_the_curve_check_stops_at_the_stage2_budget(curve_script):
    records = [{"env_steps": s, "mean_score_recent_completed_games": float(s)}
               for s in (1_000_000, 8_000_000, 9_000_000, 50_000_000)]
    steps, scores = curve_script.curve(records, curve_script.stage2.BUDGET_ENV_STEPS)
    assert list(steps) == [1_000_000, 8_000_000]
    assert list(scores) == [1_000_000.0, 8_000_000.0]


def test_the_curve_check_skips_records_logged_before_any_game_finished(curve_script):
    records = [{"env_steps": 1000, "mean_score_recent_completed_games": None},
               {"env_steps": 2000, "mean_score_recent_completed_games": 500.0}]
    steps, scores = curve_script.curve(records, 8_000_000)
    assert list(steps) == [2000] and list(scores) == [500.0]


def test_the_reported_value_is_the_last_one_at_or_below_the_budget(curve_script):
    records = [{"env_steps": 7_900_000, "mean_score_recent_completed_games": 10_000.0,
                "epsilon": 0.01},
               {"env_steps": 8_000_000, "mean_score_recent_completed_games": 11_000.0,
                "epsilon": 0.0},
               {"env_steps": 8_100_000, "mean_score_recent_completed_games": 12_000.0,
                "epsilon": 0.0}]
    row = curve_script.at_budget(records, 8_000_000)
    assert row == {"env_steps": 8_000_000, "train_score": 11_000.0, "epsilon": 0.0}
    assert curve_script.at_budget([], 8_000_000) is None


def test_the_epsilon_in_force_is_reported_beside_the_score(curve_script):
    """The two groups sit at different points of their own anneal at the same step count,
    so a training score is only readable next to the policy that produced it."""
    stage2_style = [{"env_steps": 8_000_000, "mean_score_recent_completed_games": 20_000.0,
                     "epsilon": 0.0}]
    stage1_style = [{"env_steps": 8_000_000, "mean_score_recent_completed_games": 10_000.0,
                     "epsilon": 0.0683}]
    assert curve_script.at_budget(stage2_style, 8_000_000)["epsilon"] == 0.0
    assert curve_script.at_budget(stage1_style, 8_000_000)["epsilon"] == pytest.approx(0.0683)
    # A log without the field is reported as absent rather than as zero.
    assert curve_script.at_budget(
        [{"env_steps": 100, "mean_score_recent_completed_games": 1.0}], 8_000_000)["epsilon"] is None


def test_the_curve_check_reads_logs_through_the_repository_rule(curve_script, tmp_path):
    """A resumed run logs the same steps twice; the superseded pass is the committed one."""
    path = tmp_path / "td_control_seed10.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [
        {"env_steps": 1_000_000, "mean_score_recent_completed_games": 100.0},
        {"env_steps": 2_000_000, "mean_score_recent_completed_games": 200.0},
        {"env_steps": 1_500_000, "mean_score_recent_completed_games": 150.0},
        {"env_steps": 2_500_000, "mean_score_recent_completed_games": 250.0},
    ]) + "\n")
    steps, _ = curve_script.curve(curve_script.load_log(str(path)), 8_000_000)
    assert list(steps) == sorted(steps)
