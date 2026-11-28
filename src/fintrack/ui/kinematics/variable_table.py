"""VariableTable: the editable variable table of the Kinematics tab (#16, ticket #20).

Columns: Name | Formula | Status | Type | Unit | Note. Name, Formula and Note are QLineEdits. Formula edits restart a
single-shot timer; when it fires the whole set is compiled, the Status/Type/Unit cells are updated and the set is saved
to the project. Name and Note edits are only saved (after the same delay); they never re-check the formulas.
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

from fintrack.ui.kinematics.flow_layout import FlowLayout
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
from fintrack.core.kinematics.types import REFERENCE_FRAME_LABELS
from fintrack.core.kinematics.language import FormulaError, parse_definition
from fintrack.ui.kinematics.function_help import FunctionHelpDialog
from fintrack.ui.kinematics.library_dialog import LibraryDialog

if TYPE_CHECKING:
    from fintrack.core import Project
    from fintrack.core.kinematics import CompiledSet

_COL_NAME, _COL_DEF, _COL_STATUS, _COL_TYPE, _COL_UNIT, _COL_NOTE = range(6)
_HEADERS = ["Name", "Formula", "Status", "Type", "Unit", "Note"]
_EDIT_COLS = (_COL_NAME, _COL_DEF, _COL_NOTE)
_ITEM_COLS = (_COL_STATUS, _COL_TYPE, _COL_UNIT)
_OK = "✓"
_PINNED_TINT = QColor(225, 235, 250)
_TINTED_FG = QColor(0, 0, 0)  # text on the light pinned/error tints stays black, whatever the theme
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

        self.table = QTableWidget(0, len(_HEADERS))
        self.table.setHorizontalHeaderLabels(_HEADERS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Interactive)  # every divider can be dragged
        header.setStretchLastSection(True)
        for col, width in ((_COL_NAME, 150), (_COL_DEF, 280), (_COL_STATUS, 90), (_COL_TYPE, 80), (_COL_UNIT, 60)):
            self.table.setColumnWidth(col, width)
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
        self.help_button = QPushButton("?")
        self.help_button.setToolTip("Functions you can use in a formula, with examples")
        self.help_button.setFixedWidth(self.help_button.fontMetrics().horizontalAdvance("?") + 24)
        self.show_function_help: Callable[[], None] = self._open_function_help
        self._help_dialog: FunctionHelpDialog | None = None

        buttons = FlowLayout()
        for b in (self.add_button, self.delete_button, self.up_button, self.down_button, self.save_button,
                  self.load_button, self.library_button, self.help_button):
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
        self.help_button.clicked.connect(lambda: self.show_function_help())

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.check_now)
        self._save_timer = QTimer(self)  # Name/Note edits: save only, no re-check
        self._save_timer.setSingleShot(True)
        self._save_timer.timeout.connect(self._save_project)

        self._rebuild(self.project.kinematics_state().variable_set.definitions)
        self.check_now()
        self._update_buttons()

    # ----- reading
    def variable_set(self) -> VariableSet:
        return VariableSet(tuple(
            Definition(self.row_text(i), self._pinned[i], label=self.row_label(i), note=self.row_note(i))
            for i in range(self.row_count())
        ))

    def compiled(self) -> CompiledSet:
        assert self._compiled is not None
        return self._compiled

    def row_count(self) -> int:
        return self.table.rowCount()

    def row_text(self, row: int) -> str:
        return self._edit(row).text()

    def row_label(self, row: int) -> str:
        """The row's Name (free text)."""
        return self._edit(row, _COL_NAME).text()

    def row_note(self, row: int) -> str:
        return self._edit(row, _COL_NOTE).text()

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
            edit.setCursorPosition(0)  # show the start of the text, not its end
        self._schedule_check(row)

    def set_row_label(self, row: int, text: str) -> None:
        self._set_free_text(row, _COL_NAME, text)

    def set_row_note(self, row: int, text: str) -> None:
        self._set_free_text(row, _COL_NOTE, text)

    def _set_free_text(self, row: int, col: int, text: str) -> None:
        edit = self._edit(row, col)
        if edit.text() != text:
            edit.setText(text)
            edit.setCursorPosition(0)
        self._save_timer.start(self.CHECK_DELAY_MS)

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
                defs.append(Definition(d.text, label=d.label, note=d.note))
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

    def flush(self) -> None:
        """Run any edit still waiting in its delay now (called when the tab or window closes)."""
        if self._timer.isActive():
            self.check_now()
        elif self._save_timer.isActive():
            self._save_project()

    def closeEvent(self, event) -> None:  # noqa: N802
        self.flush()
        super().closeEvent(event)

    # ----- checking
    def check_now(self) -> None:
        self._timer.stop()
        variable_set = self.variable_set()
        compiled = compile_variable_set(variable_set)
        self._compiled = compiled
        self._row_checks = list(compiled.checks)
        for row, check in enumerate(compiled.checks):
            self._show_check(row, check)
        self._save_project(variable_set)
        self._emit_selection_if_changed()
        self.variableSetChanged.emit(compiled)

    def _save_project(self, variable_set: VariableSet | None = None) -> None:
        self._save_timer.stop()
        if variable_set is None:
            variable_set = self.variable_set()
        try:
            self.project.set_kinematics_state(replace(self.project.kinematics_state(), variable_set=variable_set))
        except (OSError, FintrackError) as e:
            self.error_label.setText(f"Couldn't save the project: {e}")

    def _show_check(self, row: int, check) -> None:
        status = self.table.item(row, _COL_STATUS)
        kind = self.table.item(row, _COL_TYPE)
        unit = self.table.item(row, _COL_UNIT)
        if check.ok:
            status.setText(_OK)
            status.setToolTip("")
            kind.setText(self._type_label(check))
            unit.setText(check.unit)
            tint = _PINNED_TINT if self._pinned[row] else None
        else:
            status.setText(check.message)
            status.setToolTip(check.message)
            kind.setText("")
            unit.setText("")
            tint = _ERROR_BG
        self._paint_row(row, tint, error=not check.ok)
        self._highlight_error_span(row, None if check.ok else check.span)

    def _paint_row(self, row: int, tint: QColor | None, error: bool = False) -> None:
        """Background ``tint`` (None = the theme's) with black text on it; an error's status text is red."""
        fg = QBrush(_TINTED_FG) if tint is not None else QBrush()
        for col in _ITEM_COLS:
            item = self.table.item(row, col)
            item.setBackground(QBrush(tint) if tint is not None else QBrush())
            item.setForeground(QBrush(_ERROR_FG) if error and col == _COL_STATUS else fg)
        style = self._edit_style(tint)
        for col in _EDIT_COLS:
            self._edit(row, col).setStyleSheet(style)

    @staticmethod
    def _edit_style(tint: QColor | None) -> str:
        if tint is None:  # take the cell's own background (no black box in a dark theme)
            return "QLineEdit { background: transparent; }"
        return f"QLineEdit {{ background: {tint.name()}; color: {_TINTED_FG.name()}; }}"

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

    def _open_function_help(self) -> None:
        if self._help_dialog is None:
            self._help_dialog = FunctionHelpDialog(self)
        self._help_dialog.show()
        self._help_dialog.raise_()
        self._help_dialog.activateWindow()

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
    def _edit(self, row: int, col: int = _COL_DEF) -> QLineEdit:
        return self.table.cellWidget(row, col)

    def _rebuild(self, definitions, checks=None) -> None:
        self.library_message.setText("")
        self._building = True
        try:
            self.table.clearContents()
            self.table.setRowCount(len(definitions))
            self._pinned = [d.pinned for d in definitions]
            self._spans = {}
            pin_rank = 0
            for row, d in enumerate(definitions):
                label = d.label
                if d.pinned:  # an older file may have no Name on a reference-frame row: show (and save) the default
                    if not label and pin_rank < len(REFERENCE_FRAME_LABELS):
                        label = REFERENCE_FRAME_LABELS[pin_rank]
                    pin_rank += 1
                for col, text in ((_COL_NAME, label), (_COL_DEF, d.text), (_COL_NOTE, d.note)):
                    edit = QLineEdit(text)
                    edit.setFrame(False)
                    edit.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                    edit.setCursorPosition(0)
                    hint = {_COL_NAME: "Your own name for this row", _COL_DEF: "",
                            _COL_NOTE: "Anything you want to remember about this row"}[col]
                    edit.setToolTip(text or hint)
                    edit.textChanged.connect(lambda t, e=edit, h=hint: self._text_changed(e, t, h))
                    edit.editingFinished.connect(lambda e=edit: e.setCursorPosition(0))
                    edit.installEventFilter(self)
                    if col == _COL_DEF:
                        edit.textEdited.connect(lambda _t, e=edit: self._edited(e))
                    else:
                        edit.textEdited.connect(lambda _t: self._save_timer.start(self.CHECK_DELAY_MS))
                    self.table.setCellWidget(row, col, edit)
                for col in _ITEM_COLS:
                    item = QTableWidgetItem("")
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                    self.table.setItem(row, col, item)
                self._paint_row(row, _PINNED_TINT if d.pinned else None)
        finally:
            self._building = False
        self._row_checks = list(checks) if checks is not None else [None] * len(definitions)
        for row, check in enumerate(self._row_checks):
            if check is not None:
                self._show_check(row, check)
        self._update_buttons()

    @staticmethod
    def _text_changed(edit: QLineEdit, text: str, hint: str) -> None:
        edit.setToolTip(text or hint)

    def _row_of(self, edit: QObject, cols=(_COL_DEF,)) -> int:
        for row in range(self.row_count()):
            if any(self._edit(row, col) is edit for col in cols):
                return row
        return -1

    def _edited(self, edit: QLineEdit) -> None:
        row = self._row_of(edit)
        if row >= 0:
            self._schedule_check(row)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.FocusOut and isinstance(obj, QLineEdit):
            obj.setCursorPosition(0)
        if event.type() == QEvent.FocusIn and isinstance(obj, QLineEdit):
            row = self._row_of(obj, _EDIT_COLS)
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
