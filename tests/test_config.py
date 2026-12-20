"""Tests for the experiment configuration schema."""

from __future__ import annotations

import pytest

from nncompress.config import SCHEMA_VERSION, ConfigError, ExperimentConfig
from nncompress.paths import configs_dir


def test_roundtrip_through_yaml(tmp_path):
    config = ExperimentConfig(
        name="baseline", method="baseline", seed=7, params={"batch_size": 32}
    )
    path = config.save(tmp_path / "nested" / "cfg.yaml")

    assert path.is_file()
    assert ExperimentConfig.load(path).to_dict() == config.to_dict()


def test_defaults_are_applied():
    config = ExperimentConfig(name="x", method="baseline")

    assert config.seed == 42
    assert config.params == {}
    assert config.schema_version == SCHEMA_VERSION
    assert config.created_at


@pytest.mark.parametrize(
    "name", ["", "   ", "../escape", "has space", "-leading-dash", "a/b"]
)
def test_invalid_name_rejected(name):
    with pytest.raises(ConfigError):
        ExperimentConfig(name=name, method="baseline")


def test_unknown_key_rejected():
    with pytest.raises(ConfigError, match="unknown configuration key"):
        ExperimentConfig.from_dict(
            {"name": "x", "method": "baseline", "sparsiy": 0.5}
        )


def test_missing_required_key_rejected():
    with pytest.raises(ConfigError, match="missing required"):
        ExperimentConfig.from_dict({"name": "x"})


def test_newer_schema_rejected():
    with pytest.raises(ConfigError, match="newer than"):
        ExperimentConfig.from_dict(
            {
                "name": "x",
                "method": "baseline",
                "schema_version": SCHEMA_VERSION + 1,
            }
        )


def test_bool_seed_rejected():
    with pytest.raises(ConfigError):
        ExperimentConfig(name="x", method="baseline", seed=True)


def test_negative_seed_rejected():
    with pytest.raises(ConfigError):
        ExperimentConfig(name="x", method="baseline", seed=-1)


def test_params_must_be_mapping():
    with pytest.raises(ConfigError):
        ExperimentConfig(name="x", method="baseline", params=[1, 2])


def test_empty_params_block_becomes_empty_dict(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text("name: x\nmethod: baseline\nparams:\n", encoding="utf-8")

    assert ExperimentConfig.load(path).params == {}


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ExperimentConfig.load(tmp_path / "nope.yaml")


def test_empty_file_raises(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")

    with pytest.raises(ConfigError, match="empty"):
        ExperimentConfig.load(path)


def test_invalid_yaml_raises(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("name: [unclosed\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="invalid YAML"):
        ExperimentConfig.load(path)


def test_non_mapping_yaml_raises(tmp_path):
    path = tmp_path / "list.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="must be a mapping"):
        ExperimentConfig.load(path)


def test_example_config_is_valid():
    config = ExperimentConfig.load(configs_dir() / "example_baseline.yaml")

    assert config.method == "baseline"
    assert config.params["dataset"] == "cifar10"
