"""Capture the software and hardware environment for reproducible reporting.

Benchmark numbers are only meaningful alongside the machine and library
versions that produced them, so every experiment result will embed this
snapshot.
"""

from __future__ import annotations

import os
import platform
import subprocess
from typing import Any, Mapping

import numpy as np
import torch

from nncompress import __version__
from nncompress.paths import project_root


def _git_commit() -> str | None:
    """Short git commit hash of the checkout, or ``None`` if unavailable."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=project_root(),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = completed.stdout.strip()
    return commit or None


def collect_environment() -> dict[str, Any]:
    """Return a JSON-serialisable snapshot of the current environment."""
    return {
        "nncompress_version": __version__,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "torch_cuda_available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda,
        "numpy_version": np.__version__,
        "git_commit": _git_commit(),
    }


def format_environment(environment: Mapping[str, Any] | None = None) -> str:
    """Render an environment snapshot as an aligned ``key : value`` table."""
    snapshot = collect_environment() if environment is None else environment
    if not snapshot:
        return ""
    width = max(len(str(key)) for key in snapshot)
    return "\n".join(f"{key:<{width}} : {value}" for key, value in snapshot.items())
