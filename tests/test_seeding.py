"""Tests for deterministic seeding helpers."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from nncompress.seeding import make_generator, seed_worker, set_seed


def test_set_seed_is_reproducible():
    set_seed(123)
    first = (random.random(), float(np.random.rand()), torch.rand(3).tolist())

    set_seed(123)
    second = (random.random(), float(np.random.rand()), torch.rand(3).tolist())

    assert first == second


def test_different_seeds_differ():
    set_seed(1)
    first = torch.rand(5)

    set_seed(2)
    second = torch.rand(5)

    assert not torch.equal(first, second)


def test_negative_seed_rejected():
    with pytest.raises(ValueError):
        set_seed(-1)


def test_non_integer_seed_rejected():
    with pytest.raises(TypeError):
        set_seed(1.5)  # type: ignore[arg-type]


def test_make_generator_is_reproducible():
    first = torch.rand(4, generator=make_generator(7))
    second = torch.rand(4, generator=make_generator(7))

    assert torch.equal(first, second)


def test_seed_worker_derives_numpy_seed_from_torch():
    torch.manual_seed(99)
    expected = torch.initial_seed() % 2**32

    seed_worker(0)

    assert np.random.randint(0, 2**31 - 1) == np.random.RandomState(expected).randint(
        0, 2**31 - 1
    )
