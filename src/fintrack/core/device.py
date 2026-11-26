"""Compute device choice: CUDA when available, else CPU (Apple MPS can be added later)."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

_CUDA_SPEC = re.compile(r"cuda(:\d+)?")


@dataclass(frozen=True)
class DeviceInfo:
    device: str  # "cuda:0" | "cpu" (later "mps")
    description: str


def _probe_cuda(index: int = 0) -> DeviceInfo | None:
    """Return the CUDA device at `index`, or None when torch is missing or no such GPU is usable."""
    try:
        import torch  # lazy: fintrack.core must import without torch
    except Exception:  # a failed torch import (including DLL load errors) means no GPU for us
        return None
    if not torch.cuda.is_available():
        return None
    try:
        name = torch.cuda.get_device_name(index)
    except Exception:  # index out of range on this machine
        return None
    return DeviceInfo(f"cuda:{index}", f"GPU: {name}")


# Ordered: the first probe that finds a device wins. An Apple MPS probe can be appended later.
_PROBES: list[Callable[[], DeviceInfo | None]] = [_probe_cuda]

_CPU = DeviceInfo("cpu", "CPU")
_NO_GPU = DeviceInfo("cpu", "CPU (no CUDA GPU found)")
_CUDA_UNAVAILABLE = DeviceInfo("cpu", "CPU (CUDA requested but not available)")


def select_device(preferred: str | None = None) -> DeviceInfo:
    """Pick the compute device.

    `preferred=None` takes the first available probe, else CPU. "cpu" forces CPU. "cuda" or "cuda:N" asks for that
    GPU and falls back to CPU (saying so) when it is unavailable. Any other string raises ValueError.
    """
    if preferred is None:
        for probe in _PROBES:
            info = probe()
            if info is not None:
                return info
        return _NO_GPU
    if preferred == "cpu":
        return _CPU
    if _CUDA_SPEC.fullmatch(preferred):
        index = int(preferred.partition(":")[2] or 0)
        info = _probe_cuda(index)
        return info if info is not None else _CUDA_UNAVAILABLE
    raise ValueError(f"unknown device {preferred!r}: expected None, 'cpu', 'cuda' or 'cuda:N'")
