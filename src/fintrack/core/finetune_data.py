"""Fine-tuning training data: temp roots and the labeled-data folders DeepLabCut trains from."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from fintrack.core.models import ModelLibrary
    from fintrack.core.project import Project
    from fintrack.core.types import Pose

TEMP_PREFIX = ".finetune-"


def make_temp_root(library_root: Path) -> Path:
    raise NotImplementedError("implemented by ticket #13")


def sweep_temp_roots(library_root: Path) -> list[Path]:
    raise NotImplementedError("implemented by ticket #13")


def default_full_set_dir(library: ModelLibrary) -> Path | None:
    raise NotImplementedError("implemented by ticket #13")


def full_set_status(folder) -> tuple[Path | None, str]:
    raise NotImplementedError("implemented by ticket #13")


def full_set_frames(folder: Path, shuffle: int) -> pd.DataFrame:
    raise NotImplementedError("implemented by ticket #13")


def write_new_labels(
    project: Project, labels: Mapping[str, Mapping[int, Pose]], labeled_data: Path
) -> dict[tuple[str, int], tuple[str, str]]:
    raise NotImplementedError("implemented by ticket #13")


def write_replay(replay_dir: Path, labeled_data: Path) -> int:
    raise NotImplementedError("implemented by ticket #13")


def write_full_set(frames: pd.DataFrame, labeled_data: Path) -> int:
    raise NotImplementedError("implemented by ticket #13")
