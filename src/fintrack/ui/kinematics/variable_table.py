"""VariableTable: the editable variable table of the Kinematics tab (#16, ticket #20).

One QLineEdit per row holds the definition text. Edits restart a single-shot timer; when it fires the whole set is
compiled, the Status/Type/Unit cells are updated and the set is saved to the project.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from PySide6.QtCore import QCoreApplication, QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QInputMethodEvent, QTextCharFormat
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fintrack.core.errors import FintrackError
from fintrack.core.kinematics import (
    Definition,
    KinematicsError,
    ValueType,
    VariableSet,
    compile_variable_set,
    library,
    load_variable_set,
    save_variable_set,
)
from fintrack.core.kinematics.language import FormulaError, parse_definition
from fintrack.ui.kinematics.library_dialog import LibraryDialog

if TYPE_CHECKING:
    from fintrack.core import Project
    from fintrack.core.kinematics import CompiledSet

_COL_DEF, _COL_STATUS, _COL_TYPE, _COL_UNIT = range(4)
_OK = "✓"
_PINNED_TINT = QColor(225, 235, 250)
_ERROR_FG = QColor(200, 30, 30)
_ERROR_BG = QColor(255, 235, 235)
_TYPE_WORDS = {
    ValueType.POINT: "point",
    ValueType.VECTOR: "vector",
    ValueType.NUMBER: "number",
    ValueType.ANGLE: "angle",
    ValueType.SUMMARY: "summary",
}


class VariableTable(QWidget):
    CHECK_DELAY_MS: int = 300

    variableSetChanged = Signal(object)
    selectionChanged = Signal(object)

    def __init__(self, project: Project, parent: QWidget | None = None):
        super().__init__(parent)
        self.project = project
        self.ask_save_path: Callable[[], Path | None] = self._dialog_save_path
        self.ask_open_path: Callable[[], Path | None] = self._dialog_open_path
        self._pinned: list[bool] = []
        self._compiled: CompiledSet | None = None
        self._row_checks: list = []  # latest RowCheck per row (None for a row not yet checked), aligned with rows
        self._building = False
        self._last_selected_name: str | None = None
        self._spans: dict[int, tuple[int, int]] = {}  # row -> error span drawn in its line edit

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Definition", "Status", "Type", "Unit"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(_COL_DEF, QHeaderView.Stretch)
        header.setSectionResizeMode(_COL_STATUS, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(_COL_TYPE, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(_COL_UNIT, QHeaderView.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)

        self.choose_library_entries: Callable = self._dialog_choose_library_entries
        self.library_message = QLabel()
        self.library_message.setWordWrap(True)
        self.error_label = QLabel()
        self.error_label.setStyleSheet("color: #c81e1e;")
        self.error_label.setWordWrap(True)
        self.add_button = QPushButton("Add")
        self.delete_button = QPushButton("Delete")
        self.up_button = QPushButton("Up")
        self.down_button = QPushButton("Down")
        self.save_button = QPushButton("Save")
        self.load_button = QPushButton("Load")
        self.library_button = QPushButton("From library…")

        buttons = QHBoxLayout()
        for b in (self.add_button, self.delete_button, self.up_button, self.down_button, self.save_button,
                  self.load_button, self.library_button):
            buttons.addWidget(b)
        layout = QVBoxLayout(self)
        layout.addWidget(self.table, 1)
        layout.addLayout(buttons)
        layout.addWidget(self.library_message)
        layout.addWidget(self.error_label)

        self.add_button.clicked.connect(lambda: self.add_row())
        self.delete_button.clicked.connect(self._delete_selected)
        self.up_button.clicked.connect(lambda: self._move_selected(-1))
        self.down_button.clicked.connect(lambda: self._move_selected(1))
        self.save_button.clicked.connect(self._save_clicked)
        self.load_button.clicked.connect(self._load_clicked)
        self.library_button.clicked.connect(self._library_clicked)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.check_now)

        self._rebuild(self.project.kinematics_state().variable_set.definitions)
        self.check_now()
        self._update_buttons()

    # ----- reading
    def variable_set(self) -> VariableSet:
        return VariableSet(tuple(Definition(self.row_text(i), self._pinned[i]) for i in range(self.row_count())))

    def compiled(self) -> CompiledSet:
        assert self._compiled is not None
        return self._compiled

    def row_count(self) -> int:
        return self.table.rowCount()

    def row_text(self, row: int) -> str:
        return self._edit(row).text()

    def status_text(self, row: int) -> str:
        return self.table.item(row, _COL_STATUS).text()

    def type_text(self, row: int) -> str:
        return self.table.item(row, _COL_TYPE).text()

    def unit_text(self, row: int) -> str:
        return self.table.item(row, _COL_UNIT).text()

    def highlighted_span(self, row: int) -> tuple[int, int] | None:
        """The [start, end) error span drawn (red underline) in the row's definition, or None."""
        return self._spans.get(row)

    # ----- editing
    def set_row_text(self, row: int, text: str) -> None:
        edit = self._edit(row)
        if edit.text() != text:
            edit.setText(text)  # textEdited is not emitted for programmatic changes
        self._schedule_check(row)

    def add_row(self, text: str = "") -> int:
        defs = self.variable_set().definitions + (Definition(text),)
        self._rebuild(defs, self._row_checks + [None])
        row = len(defs) - 1
        self.select_row(row)
        self._schedule_check(row)
        return row

    def add_library_entries(self, entries) -> list[str]:
        defs = list(self.variable_set().definitions)
        pre_existing = {n for n in (self._name_of(d.text) for d in defs) if n is not None}
        defined = set(pre_existing)
        skipped: list[str] = []
        added = 0
        for entry in entries:
            for d in entry.definitions:
                name = self._name_of(d.text)
                if name in defined:
                    if name in pre_existing and name not in skipped:
                        skipped.append(name)
                    continue
                defined.add(name)
                defs.append(Definition(d.text))
                added += 1
        if added:
            self._rebuild(defs, self._row_checks + [None] * added)
            self.select_row(len(defs) - 1)
            for row in range(len(defs) - added, len(defs)):
                self._schedule_check(row)
        return skipped

    @staticmethod
    def _name_of(text: str) -> str | None:
        try:
            return parse_definition(text).name
        except FormulaError:
            return None

    def delete_row(self, row: int) -> bool:
        if not 0 <= row < self.row_count() or self._pinned[row]:
            return False
        defs = list(self.variable_set().definitions)
        del defs[row]
        checks = list(self._row_checks)
        del checks[row]
        self._rebuild(defs, checks)
        self._select_after_edit(min(row, len(defs) - 1))
        self._timer.start(self.CHECK_DELAY_MS)
        return True

    def move_row(self, row: int, delta: int) -> bool:
        target = row + delta
        if delta not in (-1, 1) or not 0 <= row < self.row_count() or not 0 <= target < self.row_count():
            return False
        if self._pinned[row] or self._pinned[target]:
            return False
        defs = list(self.variable_set().definitions)
        defs[row], defs[target] = defs[target], defs[row]
        checks = list(self._row_checks)
        checks[row], checks[target] = checks[target], checks[row]
        self._rebuild(defs, checks)
        self._select_after_edit(target)
        self._timer.start(self.CHECK_DELAY_MS)
        return True

    def selected_row(self) -> int | None:
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else None

    def select_row(self, row: int) -> None:
        self.table.selectRow(row)

    def selected_name(self) -> str | None:
        row = self.selected_row()
        if row is None or row >= len(self._row_checks) or self._row_checks[row] is None:
            return None
        return self._row_checks[row].name

    # ----- checking
    def check_now(self) -> None:
        self._timer.stop()
        variable_set = self.variable_set()
        compiled = compile_variable_set(variable_set)
        self._compiled = compiled
        self._row_checks = list(compiled.checks)
        for row, check in enumerate(compiled.checks):
            self._show_check(row, check)
        try:
            self.project.set_kinematics_state(replace(self.project.kinematics_state(), variable_set=variable_set))
        except (OSError, FintrackError) as e:
            self.error_label.setText(f"Couldn't save the project: {e}")
        self._emit_selection_if_changed()
        self.variableSetChanged.emit(compiled)

    def _show_check(self, row: int, check) -> None:
        status = self.table.item(row, _COL_STATUS)
        kind = self.table.item(row, _COL_TYPE)
        unit = self.table.item(row, _COL_UNIT)
        if check.ok:
            status.setText(_OK)
            status.setToolTip("")
            status.setForeground(QBrush())
            kind.setText(self._type_label(check))
            unit.setText(check.unit)
            tint = _PINNED_TINT if self._pinned[row] else None
        else:
            status.setText(check.message)
            status.setToolTip(check.message)
            status.setForeground(QBrush(_ERROR_FG))
            kind.setText("")
            unit.setText("")
            tint = _ERROR_BG
        for col in (_COL_STATUS, _COL_TYPE, _COL_UNIT):
            self.table.item(row, col).setBackground(QBrush(tint) if tint else QBrush())
        self._edit(row).setStyleSheet(self._edit_style(self._pinned[row], not check.ok))
        self._highlight_error_span(row, None if check.ok else check.span)

    @staticmethod
    def _edit_style(pinned: bool, error: bool) -> str:
        if error:
            return f"QLineEdit {{ background: {_ERROR_BG.name()}; }}"
        if pinned:
            return f"QLineEdit {{ background: {_PINNED_TINT.name()}; }}"
        return ""

    @staticmethod
    def _type_label(check) -> str:
        if check.value_type is None:
            return ""
        label = _TYPE_WORDS[check.value_type]
        if len(check.members) > 1:
            label += f" ×{len(check.members)}"
        return label

    def _highlight_error_span(self, row: int, span: tuple[int, int] | None) -> None:
        """Underline the error span in red without selecting it, so typing never replaces it. QLineEdit has no
        per-character formats, so they go in through an input-method event (positions relative to the cursor)."""
        edit = self._edit(row)
        attrs = []
        if span is not None and span[1] > span[0]:
            fmt = QTextCharFormat()
            fmt.setUnderlineStyle(QTextCharFormat.SpellCheckUnderline)
            fmt.setUnderlineColor(_ERROR_FG)
            fmt.setForeground(QBrush(_ERROR_FG))
            start = span[0] - edit.cursorPosition()
            attrs.append(QInputMethodEvent.Attribute(QInputMethodEvent.TextFormat, start, span[1] - span[0], fmt))
            self._spans[row] = (span[0], span[1])
        else:
            self._spans.pop(row, None)
        QCoreApplication.sendEvent(edit, QInputMethodEvent("", attrs))

    def _schedule_check(self, row: int) -> None:
        self.library_message.setText("")
        if row in self._spans:  # the text changed, so the old span no longer points at the error
            self._highlight_error_span(row, None)
        self.table.item(row, _COL_STATUS).setText("…")
        self.table.item(row, _COL_STATUS).setToolTip("")
        self.table.item(row, _COL_TYPE).setText("")
        self.table.item(row, _COL_UNIT).setText("")
        self._timer.start(self.CHECK_DELAY_MS)

    # ----- files
    def save_to(self, path) -> bool:
        try:
            save_variable_set(self.variable_set(), path)
        except (OSError, KinematicsError) as e:
            self.error_label.setText(f"Couldn't save the variable set: {e}")
            return False
        self.error_label.setText("")
        return True

    def load_from(self, path) -> bool:
        try:
            loaded = load_variable_set(path)
        except KinematicsError as e:
            self.error_label.setText(str(e))
            return False
        self.error_label.setText("")
        self._rebuild(loaded.definitions)
        self.check_now()
        return True

    def _dialog_choose_library_entries(self, entries):
        dialog = LibraryDialog(entries, self)
        try:
            return dialog.chosen() if dialog.exec() == LibraryDialog.Accepted else None
        finally:
            dialog.deleteLater()

    def _library_clicked(self) -> None:
        chosen = self.choose_library_entries(library())
        if chosen is None:
            return
        skipped = self.add_library_entries(chosen)
        if skipped:
            self.library_message.setText(f"Kept your existing rows: {', '.join(skipped)}.")

    def _dialog_save_path(self) -> Path | None:
        name, _ = QFileDialog.getSaveFileName(self, "Save variable set", "", "Variable set (*.fintrack-vars)")
        return Path(name) if name else None

    def _dialog_open_path(self) -> Path | None:
        name, _ = QFileDialog.getOpenFileName(self, "Load variable set", "", "Variable set (*.fintrack-vars)")
        return Path(name) if name else None

    def _save_clicked(self) -> None:
        path = self.ask_save_path()
        if path is not None:
            self.save_to(path)

    def _load_clicked(self) -> None:
        path = self.ask_open_path()
        if path is not None:
            self.load_from(path)

    # ----- internals
    def _edit(self, row: int) -> QLineEdit:
        return self.table.cellWidget(row, _COL_DEF)

    def _rebuild(self, definitions, checks=None) -> None:
        self.library_message.setText("")
        self._building = True
        try:
            self.table.clearContents()
            self.table.setRowCount(len(definitions))
            self._pinned = [d.pinned for d in definitions]
            self._spans = {}
            for row, d in enumerate(definitions):
                edit = QLineEdit(d.text)
                edit.setFrame(False)
                edit.installEventFilter(self)
                edit.textEdited.connect(lambda _t, e=edit: self._edited(e))
                edit.setStyleSheet(self._edit_style(d.pinned, False))
                self.table.setCellWidget(row, _COL_DEF, edit)
                for col in (_COL_STATUS, _COL_TYPE, _COL_UNIT):
                    item = QTableWidgetItem("")
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    if d.pinned:
                        item.setBackground(QBrush(_PINNED_TINT))
                    self.table.setItem(row, col, item)
        finally:
            self._building = False
        self._row_checks = list(checks) if checks is not None else [None] * len(definitions)
        for row, check in enumerate(self._row_checks):
            if check is not None:
                self._show_check(row, check)
        self._update_buttons()

    def _row_of(self, edit: QObject) -> int:
        for row in range(self.row_count()):
            if self._edit(row) is edit:
                return row
        return -1

    def _edited(self, edit: QLineEdit) -> None:
        row = self._row_of(edit)
        if row >= 0:
            self._schedule_check(row)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.FocusIn and isinstance(obj, QLineEdit):
            row = self._row_of(obj)
            if row >= 0 and row != self.selected_row():
                self.select_row(row)
        return super().eventFilter(obj, event)

    def _select_after_edit(self, row: int) -> None:
        if row >= 0:
            self.select_row(row)
        self._on_selection_changed()

    def _on_selection_changed(self) -> None:
        if self._building:
            return
        self._update_buttons()
        self._emit_selection_if_changed()

    def _emit_selection_if_changed(self) -> None:
        name = self.selected_name()
        if name != self._last_selected_name:
            self._last_selected_name = name
            self.selectionChanged.emit(name)

    def _delete_selected(self) -> None:
        row = self.selected_row()
        if row is not None:
            self.delete_row(row)

    def _move_selected(self, delta: int) -> None:
        row = self.selected_row()
        if row is not None:
            self.move_row(row, delta)

    def _update_buttons(self) -> None:
        row = self.selected_row()
        if row is None or row >= len(self._pinned) or self._pinned[row]:
            self.delete_button.setEnabled(False)
            self.up_button.setEnabled(False)
            self.down_button.setEnabled(False)
            return
        self.delete_button.setEnabled(True)
        self.up_button.setEnabled(row > 0 and not self._pinned[row - 1])
        self.down_button.setEnabled(row + 1 < len(self._pinned))
