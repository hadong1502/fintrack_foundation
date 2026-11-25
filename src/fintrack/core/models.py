"""Model library: the model packages available on this PC (outside git), with one default and a read-only base."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from fintrack.core.keypoints import KEYPOINTS
from fintrack.core.types import ModelInfo

MODEL_MANIFEST = "fintrack_model.json"
MODEL_FORMAT_VERSION = 1
BASE_MODEL_NAME = "zf_foundation_s4"


def write_model_package(
    dest: str | os.PathLike,
    *,
    name: str,
    weights: str | os.PathLike,
    config: str | os.PathLike,
    keypoints: Sequence[str] = KEYPOINTS,
    parent: str | None = None,
    created: str | None = None,
    training_data: str = "",
    settings: Mapping | None = None,
    heldout_error_px: float | None = None,
    is_base: bool = False,
    replay_dir: str | os.PathLike | None = None,
) -> ModelInfo:
    """Create the package folder `dest` (must not exist) and return its record."""
    raise NotImplementedError("implemented by ticket #5")


def read_model_info(package_dir: str | os.PathLike) -> ModelInfo:
    """Validate a package folder; ModelError if invalid."""
    raise NotImplementedError("implemented by ticket #5")


def default_library_path() -> Path:
    raise NotImplementedError("implemented by ticket #5")


class ModelLibrary:
    root: Path

    def __init__(self, root: str | os.PathLike | None = None):
        raise NotImplementedError("implemented by ticket #5")

    def list(self) -> list[ModelInfo]:
        raise NotImplementedError("implemented by ticket #5")

    def get(self, name: str) -> ModelInfo:
        """ModelError if unknown."""
        raise NotImplementedError("implemented by ticket #5")

    def default(self) -> ModelInfo | None:
        raise NotImplementedError("implemented by ticket #5")

    def set_default(self, name: str) -> None:
        raise NotImplementedError("implemented by ticket #5")

    def import_package(self, path: str | os.PathLike) -> ModelInfo:
        """Import a model package from a folder or a .zip."""
        raise NotImplementedError("implemented by ticket #5")

    def export_package(self, name: str, dest: str | os.PathLike) -> Path:
        """Write the package as a .zip and return its path."""
        raise NotImplementedError("implemented by ticket #5")

    def remove(self, name: str) -> None:
        """ReadOnlyModelError for the base model."""
        raise NotImplementedError("implemented by ticket #5")

    def register(self, package_dir: str | os.PathLike) -> ModelInfo:
        """Adopt a freshly built package (fine-tune)."""
        raise NotImplementedError("implemented by ticket #5")

    def replay_set(self, name: str) -> Path | None:
        """Folder of replay frames + labels; base model only."""
        raise NotImplementedError("implemented by ticket #5")
