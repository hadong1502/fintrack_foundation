"""LibraryDialog: pick entries from the variable library (#16, ticket #23)."""

from __future__ import annotations

from typing import Sequence

from PySide6.QtWidgets import QDialog, QLabel, QListWidget, QPlainTextEdit, QWidget

from fintrack.core.kinematics.types import LibraryEntry


class LibraryDialog(QDialog):
    entry_list: QListWidget
    formula_text: QPlainTextEdit
    description_label: QLabel
    thesis_label: QLabel

    def __init__(self, entries: Sequence[LibraryEntry], parent: QWidget | None = None):
        raise NotImplementedError

    def select(self, index: int) -> None:
        raise NotImplementedError

    def set_checked(self, index: int, on: bool) -> None:
        raise NotImplementedError

    def chosen(self) -> list[LibraryEntry]:
        raise NotImplementedError
