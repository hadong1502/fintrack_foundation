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
    RowCheck,
    VariableSet,
)

if TYPE_CHECKING:
    from fintrack.core.project import Project
    from fintrack.core.types import PoseTrack


def _stub(name: str, ticket: int):
    raise NotImplementedError(f"{name} is implemented by ticket #{ticket} of spec #16")


def check_variable_set(variable_set: VariableSet) -> list[RowCheck]:
    _stub("check_variable_set", 20)


def save_variable_set(variable_set: VariableSet, path: str | os.PathLike) -> None:
    _stub("save_variable_set", 20)


def load_variable_set(path: str | os.PathLike) -> VariableSet:
    _stub("load_variable_set", 20)


def read_pose_file(path: str | os.PathLike, likelihood_cutoff: float | None = None) -> PoseTrack:
    _stub("read_pose_file", 19)


def discover_pose_files(project: Project) -> list[PoseFileEntry]:
    _stub("discover_pose_files", 19)


def pose_file_fps(path: str | os.PathLike, project: Project | None = None) -> float | None:
    _stub("pose_file_fps", 19)


def evaluate(
    variable_set: VariableSet, track: PoseTrack, fps: float, window: tuple[int, int] | None = None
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
