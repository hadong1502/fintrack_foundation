"""Model library: the model packages available on this PC (outside git), with one default and a read-only base."""

from __future__ import annotations

import os
from pathlib import Path

from fintrack.core.types import ModelInfo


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
