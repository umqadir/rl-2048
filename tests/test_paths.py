"""Tests for the path form recorded in result files.

The pipeline records which inputs produced each result. Those records have to be identical
on every machine, otherwise two clones running the same scripts over the same artifacts
produce files that differ, and a reader cannot tell a real change from a change of
directory.
"""

import os

from rl2048 import paths


def test_repo_file_is_recorded_relative_to_the_repository_root():
    inside = os.path.join(paths.REPO_ROOT, "results", "agents_eval.json")
    assert paths.record(inside) == "results/agents_eval.json"


def test_checkpoint_is_recorded_relative_to_the_runs_directory(tmp_path):
    runs = tmp_path / "runs"
    checkpoint = runs / "td_seed1" / "ckpt_000050000384.pt"
    assert paths.record(checkpoint, base=runs) == "td_seed1/ckpt_000050000384.pt"


def test_an_explicit_root_overrides_the_package_location(tmp_path):
    """The pipeline scripts pass their own root rather than the package's.

    REPO_ROOT is derived from the installed package, so a checkout running against a
    package installed somewhere else would record the fallback form instead of the
    repository-relative one. Passing root fixes the answer to the caller's checkout.
    """
    checkout = tmp_path / "clone"
    inside = checkout / "results" / "interp" / "h1_equivariance.json"
    assert paths.record(inside, root=checkout) == "results/interp/h1_equivariance.json"
    assert paths.record(inside) == "interp/h1_equivariance.json"


def test_the_repository_root_is_the_fallback_base(tmp_path):
    """A base that does not contain the path must not swallow the repo-relative case."""
    inside = os.path.join(paths.REPO_ROOT, "results", "baselines.json")
    assert paths.record(inside, base=tmp_path) == "results/baselines.json"


def test_a_path_under_neither_root_keeps_its_run_and_file_name(tmp_path):
    """An explicitly named checkpoint outside both roots still identifies its run."""
    elsewhere = tmp_path / "archive" / "td_seed1" / "ckpt_000000100352.pt"
    recorded = paths.record(elsewhere)
    assert recorded == "td_seed1/ckpt_000000100352.pt"


def test_no_recorded_path_names_the_machine(tmp_path):
    home_style = tmp_path / "runs" / "ppo_seed0" / "ckpt_000050003968.pt"
    for recorded in (paths.record(home_style, base=tmp_path / "runs"),
                     paths.record(home_style)):
        assert not os.path.isabs(recorded)
        assert str(tmp_path) not in recorded


def test_user_expansion_is_applied_before_matching():
    """The scripts default their runs directory to ~/ml-data/rl-2048/runs.

    Without expansion, ~ would be treated as a literal directory name on one side of the
    comparison and not the other, and the checkpoint would fall through to the fallback.
    """
    base = "~/ml-data/rl-2048/runs"
    checkpoint = os.path.join(os.path.expanduser(base), "td_seed1", "ckpt_000050000384.pt")
    assert paths.record(checkpoint, base=base) == "td_seed1/ckpt_000050000384.pt"
