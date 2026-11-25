"""Filter panel on the Annotate tab (ticket #7)."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget

from fintrack.core import AnnotationSettings, Project


class FilterPanel(QWidget):
    settingsChanged = Signal(object)  # emits AnnotationSettings

    def __init__(self, project: Project, parent=None):
        super().__init__(parent)
        raise NotImplementedError("ticket #7 task 3")

    def settings(self) -> AnnotationSettings:
        raise NotImplementedError("ticket #7 task 3")
