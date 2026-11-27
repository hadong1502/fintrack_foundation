"""LibraryDialog: pick entries from the variable library (#16, ticket #23)."""

from __future__ import annotations

from typing import Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from fintrack.core.kinematics.types import LibraryEntry


class LibraryDialog(QDialog):
    """Checkable list of library titles on the left; the selected entry's formulas, description and thesis note
    on the right."""

    def __init__(self, entries: Sequence[LibraryEntry], parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Variable library")
        self._entries = list(entries)

        self.entry_list = QListWidget()
        for entry in self._entries:
            item = QListWidgetItem(entry.title)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked)
            self.entry_list.addItem(item)

        self.formula_text = QPlainTextEdit()
        self.formula_text.setReadOnly(True)
        self.formula_text.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.description_label = QLabel()
        self.description_label.setWordWrap(True)
        self.thesis_label = QLabel()
        self.thesis_label.setWordWrap(True)

        right = QVBoxLayout()
        right.addWidget(QLabel("Formulas"))
        right.addWidget(self.formula_text, 1)
        right.addWidget(QLabel("What it means"))
        right.addWidget(self.description_label)
        right.addWidget(QLabel("Relation to the thesis"))
        right.addWidget(self.thesis_label)
        right.addStretch(1)

        body = QHBoxLayout()
        body.addWidget(self.entry_list, 1)
        body.addLayout(right, 2)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Tick the variables to add. They become ordinary rows you can edit."))
        layout.addLayout(body, 1)
        layout.addWidget(buttons)
        self.resize(780, 520)

        self.entry_list.currentRowChanged.connect(self._show)
        if self._entries:
            self.select(0)

    def select(self, index: int) -> None:
        self.entry_list.setCurrentRow(index)
        self._show(index)

    def _show(self, index: int) -> None:
        if not 0 <= index < len(self._entries):
            return
        entry = self._entries[index]
        self.formula_text.setPlainText("\n".join(d.text for d in entry.definitions))
        self.description_label.setText(entry.description)
        self.thesis_label.setText(entry.thesis_note)

    def set_checked(self, index: int, on: bool) -> None:
        self.entry_list.item(index).setCheckState(Qt.Checked if on else Qt.Unchecked)

    def chosen(self) -> list[LibraryEntry]:
        return [e for i, e in enumerate(self._entries) if self.entry_list.item(i).checkState() == Qt.Checked]
