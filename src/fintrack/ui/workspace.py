"""Video workspace (stub: implemented by ticket #3 task 4)."""

from __future__ import annotations

from PySide6.QtWidgets import QWidget

from fintrack.core import Project, VideoSource


class VideoWorkspace(QWidget):
    def __init__(self, project: Project, parent=None):
        raise NotImplementedError

    def current_source(self) -> VideoSource | None:
        raise NotImplementedError
