"""Label review grid (ticket #11): stub."""

from __future__ import annotations

from PySide6.QtWidgets import QWidget

from fintrack.core import Project


class ReviewGrid(QWidget):
    def __init__(self, project: Project, parent=None):
        super().__init__(parent)
        raise NotImplementedError("implemented by ticket #11")
