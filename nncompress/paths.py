"""Filesystem locations used by the toolkit.

Every path is derived from :func:`project_root`, so no module hardcodes an
absolute path. The root can be overridden with the ``NNCOMPRESS_ROOT``
environment variable, and the dataset location with ``NNCOMPRESS_DATA_DIR``.
This matters when the package is installed non-editable (where the package
directory lives inside ``site-packages``) or when running from another cwd.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT_ENV_VAR = "NNCOMPRESS_ROOT"
DATA_ENV_VAR = "NNCOMPRESS_DATA_DIR"

# A file that only exists at the repository root. Used to locate the root when
# walking upwards from this module's location.
_ROOT_MARKER = "pyproject.toml"


def project_root() -> Path:
    """Return the repository root directory.

    Resolution order:

    1. ``$NNCOMPRESS_ROOT`` if set.
    2. The nearest ancestor of this file containing ``pyproject.toml``.
    3. The current working directory (fallback for unusual installs).
    """
    override = os.environ.get(ROOT_ENV_VAR)
    if override:
        return Path(override).expanduser().resolve()

    for parent in Path(__file__).resolve().parents:
        if (parent / _ROOT_MARKER).is_file():
            return parent

    return Path.cwd().resolve()


def data_dir() -> Path:
    """Directory where datasets are downloaded and cached."""
    override = os.environ.get(DATA_ENV_VAR)
    if override:
        return Path(override).expanduser().resolve()
    return project_root() / "data"


def checkpoints_dir() -> Path:
    """Directory holding trained model checkpoints."""
    return project_root() / "checkpoints"


def configs_dir() -> Path:
    """Directory holding experiment configuration files."""
    return project_root() / "experiments" / "configs"


def results_dir() -> Path:
    """Directory holding per-experiment result files."""
    return project_root() / "experiments" / "results"


def reports_dir() -> Path:
    """Directory holding generated reports and plots."""
    return project_root() / "reports"


def ensure_dir(path: str | Path) -> Path:
    """Create ``path`` (and parents) if needed and return it as a :class:`Path`."""
    resolved = Path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved
