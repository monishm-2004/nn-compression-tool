"""Tests for path resolution."""

from __future__ import annotations

from nncompress import paths


def test_project_root_contains_pyproject():
    assert (paths.project_root() / "pyproject.toml").is_file()


def test_root_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ROOT_ENV_VAR, str(tmp_path))

    assert paths.project_root() == tmp_path.resolve()


def test_data_dir_override(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.DATA_ENV_VAR, str(tmp_path / "ds"))

    assert paths.data_dir() == (tmp_path / "ds").resolve()


def test_ensure_dir_creates_nested_directories(tmp_path):
    target = tmp_path / "a" / "b" / "c"

    assert paths.ensure_dir(target) == target
    assert target.is_dir()


def test_artifact_dirs_live_under_project_root():
    root = paths.project_root()

    assert paths.checkpoints_dir() == root / "checkpoints"
    assert paths.configs_dir() == root / "experiments" / "configs"
    assert paths.results_dir() == root / "experiments" / "results"
    assert paths.reports_dir() == root / "reports"
