"""Functions whose bodies later tickets of spec #16 implement; here they only fix the signatures."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from fintrack.core.kinematics.types import (
    Evaluation,
    LibraryEntry,
    PoseFileEntry,
    VariableSet,
)

if TYPE_CHECKING:
    from fintrack.core.project import Project
    from fintrack.core.types import PoseTrack


def _stub(name: str, ticket: int):
    raise NotImplementedError(f"{name} is implemented by ticket #{ticket} of spec #16")


def evaluate(
    variable_set: VariableSet,
    track: PoseTrack,
    fps: float,
    window: tuple[int, int] | None = None,
    *,
    geometry_frames: Sequence[int] | None = None,
) -> Evaluation:
    _stub("evaluate", 21)


def example_pose() -> PoseTrack:
    _stub("example_pose", 21)


def library() -> tuple[LibraryEntry, ...]:
    _stub("library", 23)


def export_kinematics(
    items: Sequence[tuple[PoseFileEntry, Evaluation]], variable_set: VariableSet, folder: str | os.PathLike
) -> list[Path]:
    _stub("export_kinematics", 24)
