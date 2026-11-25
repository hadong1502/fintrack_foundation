"""Build the base model package from the zf_foundation DeepLabCut project (read only)."""

from __future__ import annotations

from pathlib import Path

from fintrack.core import ModelInfo


def build(
    project: Path,
    out: Path,
    shuffle: int = 4,
    trainingsetindex: int = 3,
    snapshot: str = "snapshot-012",
    replay_n: int = 400,
    seed: int = 0,
) -> ModelInfo:
    raise NotImplementedError


def main(argv: list[str] | None = None) -> int:
    raise NotImplementedError
