"""Model architectures and checkpoint loading (Phase 1).

Will contain a CIFAR-10-compatible ResNet-18 and a safe checkpoint loader that
validates state-dict keys before loading.
"""

from __future__ import annotations
