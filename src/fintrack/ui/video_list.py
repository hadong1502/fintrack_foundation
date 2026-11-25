"""Video list widget (stub: implemented by ticket #3 task 4)."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget

from fintrack.core import Project


class VideoListWidget(QWidget):
    currentVideoChanged = Signal(object)
    tickedChanged = Signal(list)

    def __init__(self, project: Project, parent=None):
        raise NotImplementedError

    def refresh(self) -> None:
        raise NotImplementedError

    def add_paths(self, paths: Sequence[str | os.PathLike]) -> list[str]:
        raise NotImplementedError

    def relocate(self, video_id: str, new_path: str | os.PathLike) -> None:
        raise NotImplementedError

    def remove(self, video_ids: Sequence[str]) -> None:
        raise NotImplementedError

    def ticked_ids(self) -> list[str]:
        raise NotImplementedError

    def set_ticked(self, video_ids: Iterable[str]) -> None:
        raise NotImplementedError

    def tick_all(self, on: bool = True) -> None:
        raise NotImplementedError

    def current_id(self) -> str | None:
        raise NotImplementedError

    def set_current(self, video_id: str) -> None:
        raise NotImplementedError
