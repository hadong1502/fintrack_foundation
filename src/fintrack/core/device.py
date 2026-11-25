"""Compute device choice: CUDA when available, else CPU (Apple MPS can be added later)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DeviceInfo:
    device: str  # "cuda:0" | "cpu" (later "mps")
    description: str


def select_device(preferred: str | None = None) -> DeviceInfo:
    raise NotImplementedError("implemented by ticket #5")
