"""PoseFilesPanel: the pose-file list of the Kinematics tab (ticket #19 of spec #16). Stub: signatures only."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QLabel, QWidget

if TYPE_CHECKING:
    from fintrack.core import Project
    from fintrack.core.kinematics import PoseFileEntry


class PoseFilesPanel(QWidget):
    entriesChanged = Signal()
    error_label: QLabel
    ask_fps: Callable[[Path], float | None]

    def __init__(self, project: Project, parent: QWidget | None = None):
        super().__init__(parent)
        self.project = project

    def entries(self) -> list[PoseFileEntry]:
        raise NotImplementedError

    def run_dates(self, video_id: str) -> list[str]:
        raise NotImplementedError

    def choose_run(self, video_id: str, run_date: str) -> None:
        raise NotImplementedError

    def add_files(self, paths: Sequence[str | os.PathLike]) -> list[PoseFileEntry]:
        raise NotImplementedError

    def set_ticked(self, path: str | os.PathLike, on: bool) -> None:
        raise NotImplementedError

    def set_window(self, path: str | os.PathLike, window: tuple[int, int] | None) -> None:
        raise NotImplementedError

    def set_likelihood_cutoff(self, path: str | os.PathLike, value: float | None) -> None:
        raise NotImplementedError

    def remove(self, path: str | os.PathLike) -> None:
        raise NotImplementedError

    def relocate(self, path: str | os.PathLike, new_path: str | os.PathLike) -> None:
        raise NotImplementedError

    def is_missing(self, path: str | os.PathLike) -> bool:
        raise NotImplementedError
