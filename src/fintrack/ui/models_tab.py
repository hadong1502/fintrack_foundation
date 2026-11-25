"""Models tab: the model library table with import, export, default and remove (ticket #5)."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget

from fintrack.core import ModelLibrary


class ModelsTab(QWidget):
    modelsChanged = Signal()

    def __init__(self, library: ModelLibrary, parent=None):
        super().__init__(parent)
        raise NotImplementedError

    def refresh(self) -> None:
        raise NotImplementedError

    def import_path(self, path: str | os.PathLike) -> bool:
        raise NotImplementedError

    def export_selected(self, dest: str | os.PathLike) -> Path | None:
        raise NotImplementedError

    def set_selected_default(self) -> None:
        raise NotImplementedError

    def remove_selected(self) -> bool:
        raise NotImplementedError

    def select(self, name: str) -> None:
        raise NotImplementedError
