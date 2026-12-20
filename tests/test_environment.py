"""Tests for the environment snapshot."""

from __future__ import annotations

import json

from nncompress.environment import collect_environment, format_environment


def test_collect_environment_has_expected_keys():
    environment = collect_environment()

    for key in (
        "nncompress_version",
        "python_version",
        "torch_version",
        "numpy_version",
        "torch_cuda_available",
        "cpu_count",
    ):
        assert key in environment


def test_environment_is_json_serialisable():
    json.dumps(collect_environment())


def test_format_environment_aligns_keys():
    text = format_environment({"a": 1, "bb": 2})

    assert text.splitlines() == ["a  : 1", "bb : 2"]
