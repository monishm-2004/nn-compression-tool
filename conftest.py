"""Pytest bootstrap.

Allows ``pytest`` to import the ``nncompress`` package straight from a clone,
without requiring ``pip install -e .`` first. When the package *is* installed,
this is a harmless no-op.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
