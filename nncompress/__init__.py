"""nncompress -- a modular toolkit for compressing and benchmarking PyTorch models.

The package is deliberately cheap to import: heavy dependencies (``torch``,
``torchvision``) are imported by the submodules that actually need them rather
than here. That keeps ``nncompress version`` fast and lets configuration-only
tooling run without loading PyTorch.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
