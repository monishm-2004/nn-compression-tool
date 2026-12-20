"""Tests for device resolution."""

from __future__ import annotations

import pytest
import torch

from nncompress.utils.device import resolve_device


def test_cpu_string():
    assert resolve_device("cpu") == torch.device("cpu")


def test_none_is_auto():
    assert resolve_device(None).type in {"cpu", "cuda", "mps"}


def test_torch_device_passthrough():
    assert resolve_device(torch.device("cpu")) == torch.device("cpu")


def test_whitespace_and_case_are_normalised():
    assert resolve_device("  CPU ") == torch.device("cpu")


@pytest.mark.parametrize("bad", ["", "   ", "gpu", "tpu", "cuda:abc"])
def test_invalid_specs_rejected(bad):
    with pytest.raises(ValueError):
        resolve_device(bad)


def test_wrong_type_rejected():
    with pytest.raises(TypeError):
        resolve_device(123)  # type: ignore[arg-type]


@pytest.mark.skipif(torch.cuda.is_available(), reason="CUDA is available")
def test_cuda_unavailable_raises():
    with pytest.raises(ValueError, match="CUDA"):
        resolve_device("cuda")


@pytest.mark.skipif(torch.cuda.is_available(), reason="CUDA is available")
def test_auto_falls_back_to_cpu():
    assert resolve_device("auto").type == "cpu"
