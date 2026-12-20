"""Tests for the command-line interface."""

from __future__ import annotations

import json

from nncompress.cli import main
from nncompress.paths import configs_dir


def test_version_command(capsys):
    assert main(["version"]) == 0
    assert "nncompress" in capsys.readouterr().out


def test_env_json(capsys):
    assert main(["env", "--json"]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert "torch_version" in payload


def test_no_command_prints_help(capsys):
    assert main([]) == 0
    assert "usage" in capsys.readouterr().out.lower()


def test_config_check_valid_file(capsys):
    path = configs_dir() / "example_baseline.yaml"

    assert main(["config-check", str(path)]) == 0
    assert "OK" in capsys.readouterr().out


def test_config_check_missing_file(capsys, tmp_path):
    assert main(["config-check", str(tmp_path / "missing.yaml")]) == 1
    assert "error" in capsys.readouterr().err


def test_config_check_invalid_file(capsys, tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("name: x\n", encoding="utf-8")

    assert main(["config-check", str(path)]) == 1
    assert "missing required" in capsys.readouterr().err
