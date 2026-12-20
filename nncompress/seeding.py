"""Deterministic seeding helpers.

Reproducibility is a stated project requirement, so seeding is centralised here
instead of being scattered across scripts.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, *, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch random number generators.

    Args:
        seed: Non-negative integer seed.
        deterministic: When ``True``, also ask PyTorch to use deterministic
            algorithms and disable cuDNN autotuning. This can be slower and may
            raise for operations without a deterministic implementation, so it
            is opt-in rather than the default.

    Note:
        ``PYTHONHASHSEED`` is set for child processes only; it cannot change
        hashing in the already-running interpreter.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_generator(seed: int) -> torch.Generator:
    """Return a seeded :class:`torch.Generator` for DataLoader shuffling."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def seed_worker(worker_id: int) -> None:
    """DataLoader ``worker_init_fn`` that seeds each worker deterministically.

    PyTorch already gives every worker a distinct base seed; deriving the
    Python/NumPy seeds from it keeps all three libraries in sync per worker.
    """
    del worker_id  # the base seed already differs per worker
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
