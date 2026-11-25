"""Models tab: the model library table with import, export, default and remove (ticket #5)."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fintrack.core import ModelError, ModelLibrary

HEADERS = ["Name", "Parent", "Created", "Training data", "Held-out error (px)", "Default", "Base"]
_STAR = "★"
_YES = "yes"


class ModelsTab(QWidget):
    """Lists the models in a `ModelLibrary`; import, export, set default and remove."""

    modelsChanged = Signal()

    def __init__(self, library: ModelLibrary, parent=None):
        super().__init__(parent)
        self._library = library
        self.table = QTableWidget(0, len(HEADERS), self)
        self.table.setHorizontalHeaderLabels(HEADERS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._update_buttons)

        self.import_button = QPushButton("Import package…", self)
        self.import_folder_button = QPushButton("Import folder…", self)
        self.export_button = QPushButton("Export…", self)
        self.default_button = QPushButton("Set as default", self)
        self.remove_button = QPushButton("Remove", self)
        self.message_label = QLabel("", self)
        self.message_label.setWordWrap(True)

        self.import_button.clicked.connect(self._on_import_package)
        self.import_folder_button.clicked.connect(self._on_import_folder)
        self.export_button.clicked.connect(self._on_export)
        self.default_button.clicked.connect(self.set_selected_default)
        self.remove_button.clicked.connect(self._on_remove)

        buttons = QHBoxLayout()
        for button in (self.import_button, self.import_folder_button, self.export_button,
                       self.default_button, self.remove_button):
            buttons.addWidget(button)
        buttons.addStretch(1)
        layout = QVBoxLayout(self)
        layout.addLayout(buttons)
        layout.addWidget(self.table)
        layout.addWidget(self.message_label)
        self.refresh()

    # ---- table ----
    def _selected_row(self) -> int | None:
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else None

    def _selected_name(self) -> str | None:
        row = self._selected_row()
        return None if row is None else self.table.item(row, 0).text()

    def refresh(self) -> None:
        keep = self._selected_name()
        try:
            models = self._library.list()
            default = self._library.default()
        except ModelError as err:
            self.message_label.setText(str(err))
            return
        default_name = default.name if default is not None else None
        self.table.setRowCount(len(models))
        for row, info in enumerate(models):
            error = "" if info.heldout_error_px is None else f"{info.heldout_error_px:.2f}"
            cells = [info.name, info.parent or "", info.created, info.training_data, error,
                     _STAR if info.name == default_name else "", _YES if info.is_base else ""]
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if col >= 5:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row, col, item)
        self.table.resizeColumnsToContents()
        if keep is not None:
            self.select(keep)
        self._update_buttons()

    def select(self, name: str) -> None:
        for row in range(self.table.rowCount()):
            if self.table.item(row, 0).text() == name:
                self.table.selectRow(row)
                break
        self._update_buttons()

    def _update_buttons(self) -> None:
        row = self._selected_row()
        has = row is not None
        is_base = has and self.table.item(row, 6).text() == _YES
        self.export_button.setEnabled(has)
        self.default_button.setEnabled(has)
        self.remove_button.setEnabled(has and not is_base)

    # ---- actions ----
    def import_path(self, path: str | os.PathLike) -> bool:
        try:
            info = self._library.import_package(path)
        except ModelError as err:
            self.message_label.setText(str(err))
            return False
        self.refresh()
        self.message_label.setText(f"Imported {info.name}.")
        self.modelsChanged.emit()
        return True

    def export_selected(self, dest: str | os.PathLike) -> Path | None:
        name = self._selected_name()
        if name is None:
            self.message_label.setText("Select a model to export.")
            return None
        try:
            out = self._library.export_package(name, dest)
        except (ModelError, OSError) as err:
            self.message_label.setText(str(err))
            return None
        self.message_label.setText(f"Exported {name} to {out}.")
        return out

    def set_selected_default(self) -> None:
        name = self._selected_name()
        if name is None:
            return
        try:
            self._library.set_default(name)
        except ModelError as err:
            self.message_label.setText(str(err))
            return
        self.refresh()
        self.message_label.setText(f"{name} is now the default model.")
        self.modelsChanged.emit()

    def remove_selected(self) -> bool:
        name = self._selected_name()
        if name is None:
            return False
        try:
            self._library.remove(name)
        except ModelError as err:
            self.message_label.setText(str(err))
            return False
        self.refresh()
        self.message_label.setText(f"Removed {name}.")
        self.modelsChanged.emit()
        return True

    # ---- button slots (dialogs) ----
    def _on_import_package(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import model package", "", "Model package (*.zip)")
        if path:
            self.import_path(path)

    def _on_import_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Import model package folder")
        if path:
            self.import_path(path)

    def _on_export(self) -> None:
        if self._selected_name() is None:
            return
        dest = QFileDialog.getExistingDirectory(self, "Export model package to folder")
        if dest:
            self.export_selected(dest)

    def _on_remove(self) -> None:
        name = self._selected_name()
        if name is None:
            return
        answer = QMessageBox.question(self, "Remove model", f"Remove model '{name}'? This cannot be undone.")
        if answer == QMessageBox.StandardButton.Yes:
            self.remove_selected()
