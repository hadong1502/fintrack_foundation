"""VariableTable: the editable variable table of the Kinematics tab (#16, ticket #20). Interface stub."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Callable

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QLabel, QPushButton, QWidget

if TYPE_CHECKING:
    from fintrack.core import Project
    from fintrack.core.kinematics import CompiledSet, VariableSet


class VariableTable(QWidget):
    CHECK_DELAY_MS: int = 300

    variableSetChanged = Signal(object)
    selectionChanged = Signal(object)

    def __init__(self, project: Project, parent: QWidget | None = None):
        super().__init__(parent)
        self.project = project
        self.ask_save_path: Callable[[], Path | None] = lambda: None
        self.ask_open_path: Callable[[], Path | None] = lambda: None
        self.error_label = QLabel()
        self.add_button = QPushButton("Add")
        self.delete_button = QPushButton("Delete")
        self.up_button = QPushButton("Up")
        self.down_button = QPushButton("Down")
        self.save_button = QPushButton("Save")
        self.load_button = QPushButton("Load")
        self.library_button = QPushButton("From library…")

    def variable_set(self) -> VariableSet:
        raise NotImplementedError

    def compiled(self) -> CompiledSet:
        raise NotImplementedError

    def row_count(self) -> int:
        raise NotImplementedError

    def row_text(self, row: int) -> str:
        raise NotImplementedError

    def set_row_text(self, row: int, text: str) -> None:
        raise NotImplementedError

    def check_now(self) -> None:
        raise NotImplementedError

    def status_text(self, row: int) -> str:
        raise NotImplementedError

    def type_text(self, row: int) -> str:
        raise NotImplementedError

    def unit_text(self, row: int) -> str:
        raise NotImplementedError

    def add_row(self, text: str = "") -> int:
        raise NotImplementedError

    def delete_row(self, row: int) -> bool:
        raise NotImplementedError

    def move_row(self, row: int, delta: int) -> bool:
        raise NotImplementedError

    def selected_row(self) -> int | None:
        raise NotImplementedError

    def select_row(self, row: int) -> None:
        raise NotImplementedError

    def selected_name(self) -> str | None:
        raise NotImplementedError

    def save_to(self, path) -> None:
        raise NotImplementedError

    def load_from(self, path) -> bool:
        raise NotImplementedError
