"""Device selection with explicit, actionable errors.

Silently falling back to CPU when a user asked for CUDA hides configuration
mistakes and produces misleading benchmark numbers, so unsupported requests
raise instead of degrading.
"""

from __future__ import annotations

import torch

_HELP = "expected 'auto', 'cpu', 'cuda', 'cuda:<index>', or 'mps'"


def _mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def _validate(device: torch.device) -> torch.device:
    if device.type == "cpu":
        return device

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(
                "CUDA was requested but is not available in this PyTorch build. "
                "Install a CUDA-enabled PyTorch wheel, or use device='cpu'."
            )
        index = 0 if device.index is None else device.index
        count = torch.cuda.device_count()
        if index >= count:
            raise ValueError(
                f"cuda:{index} was requested but only {count} CUDA device(s) are visible"
            )
        return torch.device("cuda", index)

    if device.type == "mps":
        if not _mps_available():
            raise ValueError(
                "MPS was requested but the MPS backend is not available on this machine"
            )
        return device

    raise ValueError(f"unsupported device type {device.type!r}; {_HELP}")


def resolve_device(device: str | torch.device | None = "auto") -> torch.device:
    """Resolve a device specification into a concrete :class:`torch.device`.

    Args:
        device: ``"auto"`` (CUDA, then MPS, then CPU), ``"cpu"``, ``"cuda"``,
            ``"cuda:<index>"``, ``"mps"``, an existing ``torch.device``, or
            ``None`` (treated as ``"auto"``).

    Raises:
        TypeError: If ``device`` is not a string, ``torch.device``, or ``None``.
        ValueError: If the specification is malformed or the requested backend
            is unavailable.
    """
    if device is None:
        device = "auto"

    if isinstance(device, torch.device):
        return _validate(device)

    if not isinstance(device, str):
        raise TypeError(
            f"device must be a string, torch.device, or None, got {type(device).__name__}"
        )

    spec = device.strip().lower()
    if not spec:
        raise ValueError(f"device must not be empty; {_HELP}")

    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda", 0)
        if _mps_available():
            return torch.device("mps")
        return torch.device("cpu")

    try:
        parsed = torch.device(spec)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"unrecognised device {device!r}; {_HELP}") from exc

    return _validate(parsed)
