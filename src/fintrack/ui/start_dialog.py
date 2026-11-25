"""Start dialog: create or open a fintrack project."""

from __future__ import annotations

import os

from PySide6.QtWidgets import QDialog


class StartDialog(QDialog):
    def __init__(self, parent=None):
        raise NotImplementedError

    def create_project(self, folder: str | os.PathLike, name: str | None = None) -> bool:
        raise NotImplementedError

    def open_project(self, folder: str | os.PathLike) -> bool:
        raise NotImplementedError
