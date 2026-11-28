"""UX round after PR #26 (#16), package P3, UI side: the variable table's Name and Note columns, readable pinned rows,
the "?" function reference, and the plain-language library dialog (.devflow/runs/iss-16-ux-round.md, package P3)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QLineEdit

from fintrack.core import Project
from fintrack.core.kinematics import Definition, VariableSet, check_variable_set, library
from fintrack.core.kinematics.checker import FUNCTIONS
from fintrack.ui.kinematics import LibraryDialog

WAIT = 5000
OK = "✓"
FAMILY = "theta[i] = angle(v_inv, p_t[i] - p_sb) for i = 1..9"
PHI = "phi[i] = angle(p_t[i-1] - p_t[i-2], p_t[i] - p_t[i-1]) for i = 1..9"
README = Path(__file__).resolve().parents[2] / "README.md"


def _open(qtbot, project):
    from fintrack.ui import MainWindow

    window = MainWindow(project)
    qtbot.addWidget(window)
    return window


def _table(qtbot, tmp_path):
    return _open(qtbot, Project.create(tmp_path / "p")).kinematics_tab.table


# --- columns ------------------------------------------------------------------------------------------------------


def test_columns_left_to_right(qtbot, tmp_path):
    table = _table(qtbot, tmp_path)
    headers = [table.table.horizontalHeaderItem(c).text() for c in range(table.table.columnCount())]
    assert headers == ["Name", "Formula", "Status", "Type", "Unit", "Note"]


def test_formula_column_holds_the_row_text(qtbot, tmp_path):
    table = _table(qtbot, tmp_path)
    row = table.add_row(FAMILY)
    assert table.table.cellWidget(row, 1).text() == FAMILY


def test_typing_a_name_and_note_sets_them(qtbot, tmp_path):
    table = _table(qtbot, tmp_path)
    row = table.add_row(FAMILY)
    name_edit, note_edit = table.table.cellWidget(row, 0), table.table.cellWidget(row, 5)
    assert isinstance(name_edit, QLineEdit) and isinstance(note_edit, QLineEdit)
    qtbot.keyClicks(name_edit, "Tail swing")
    qtbot.keyClicks(note_edit, "My note")
    assert (table.row_label(row), table.row_note(row)) == ("Tail swing", "My note")


def test_name_and_note_are_in_the_variable_set(qtbot, tmp_path):
    table = _table(qtbot, tmp_path)
    row = table.add_row(FAMILY)
    table.set_row_label(row, "Tail swing")
    table.set_row_note(row, "My note")
    d = table.variable_set().definitions[row]
    assert (d.text, d.label, d.note) == (FAMILY, "Tail swing", "My note")


def test_name_and_note_are_saved_with_the_project(qtbot, tmp_path):
    window = _open(qtbot, Project.create(tmp_path / "p"))
    table = window.kinematics_tab.table
    row = table.add_row(FAMILY)
    table.set_row_label(row, "Tail swing")
    table.set_row_note(row, "My note")
    qtbot.waitUntil(lambda: [d.note for d in window.project.kinematics_state().variable_set.definitions][row:]
                    == ["My note"], timeout=WAIT)
    window.close()
    window.project.close()
    again = _open(qtbot, Project.open(tmp_path / "p")).kinematics_tab.table
    assert (again.row_label(row), again.row_note(row), again.row_text(row)) == ("Tail swing", "My note", FAMILY)


def test_editing_a_name_does_not_recheck_the_formulas(qtbot, tmp_path):
    table = _table(qtbot, tmp_path)
    row = table.add_row(FAMILY)
    table.check_now()
    seen = []
    table.variableSetChanged.connect(seen.append)
    table.set_row_label(row, "Tail swing")
    qtbot.wait(table.CHECK_DELAY_MS + 200)
    assert (seen, table.status_text(row)) == ([], OK)


def test_load_and_save_keep_name_and_note(qtbot, tmp_path):
    table = _table(qtbot, tmp_path)
    row = table.add_row(FAMILY)
    table.set_row_label(row, "Tail swing")
    table.set_row_note(row, "My note")
    path = tmp_path / "set.fintrack-vars"
    assert table.save_to(path)
    other = _open(qtbot, Project.create(tmp_path / "q")).kinematics_tab.table
    assert other.load_from(path)
    assert (other.row_label(row), other.row_note(row)) == ("Tail swing", "My note")


def test_library_rows_get_the_entry_name_and_note(qtbot, tmp_path):
    table = _table(qtbot, tmp_path)
    n0 = table.row_count()
    entry = library()[6]  # Lateral tail position: L then D
    table.add_library_entries([entry])
    got = [(table.row_label(r), table.row_note(r)) for r in (n0, n0 + 1)]
    assert got == [(d.label, d.note) for d in entry.definitions] and got[1] == (entry.title, entry.description)


# --- pinned rows are readable -------------------------------------------------------------------------------------


@pytest.fixture
def dark_palette(qapp):
    old = QPalette(qapp.palette())
    pal = QPalette(old)
    for role in (QPalette.Text, QPalette.WindowText):
        pal.setColor(role, QColor("#ffffff"))
    pal.setColor(QPalette.Base, QColor("#202020"))
    qapp.setPalette(pal)
    yield
    qapp.setPalette(old)


def test_pinned_row_text_is_black_even_with_a_dark_palette(qtbot, tmp_path, dark_palette):
    table = _table(qtbot, tmp_path)
    table.check_now()
    colours = set()
    for row in range(3):
        for col in (0, 1, 5):
            edit = table.table.cellWidget(row, col)
            assert isinstance(edit, QLineEdit), (row, col)
            edit.ensurePolished()
            colours.add(edit.palette().color(QPalette.Text).name())
        for col in (2, 3, 4):
            colours.add(table.table.item(row, col).foreground().color().name())
    assert colours == {"#000000"}


# --- the "?" function reference ------------------------------------------------------------------------------------


def test_help_button_sits_with_the_table_buttons(qtbot, tmp_path):
    table = _table(qtbot, tmp_path)
    assert (table.help_button.text(), table.help_button.parent() is table.add_button.parent()) == ("?", True)


def test_help_button_opens_the_function_reference(qtbot, tmp_path):
    table = _table(qtbot, tmp_path)
    calls = []
    table.show_function_help = lambda: calls.append(1)
    qtbot.mouseClick(table.help_button, Qt.LeftButton)
    assert calls == [1]


def test_help_covers_every_function():
    from fintrack.ui.kinematics.function_help import FUNCTION_HELP

    names = [re.match(r"(\w+)\(", h.signature).group(1) for h in FUNCTION_HELP]
    assert (sorted(names), len(names)) == (sorted(FUNCTIONS), len(FUNCTIONS))


def test_every_help_example_checks_clean():
    from fintrack.ui.kinematics.function_help import FUNCTION_HELP

    base = VariableSet.default().definitions + (Definition(FAMILY), Definition(PHI))
    bad = []
    for h in FUNCTION_HELP:
        check = check_variable_set(VariableSet(base + (Definition(h.example),)))[-1]
        if not check.ok or h.signature.split("(")[0] + "(" not in h.example:
            bad.append((h.example, check.message))
    assert bad == []


def test_help_dialog_shows_each_line_and_example(qtbot):
    from fintrack.ui.kinematics.function_help import FUNCTION_HELP, FunctionHelpDialog

    dialog = FunctionHelpDialog()
    qtbot.addWidget(dialog)
    text = dialog.text()
    assert [h.signature for h in FUNCTION_HELP if not (h.signature in text and h.returns in text
                                                      and h.example in text)] == []


def _readme_function_rows() -> list[tuple[str, str, str]]:
    rows = []
    for line in README.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\| `([a-z]+\(.*?\))` \| (.+?) \| `(.+?)` \|$", line.strip())
        if m:
            rows.append(m.groups())
    return rows


def test_readme_function_table_matches_the_help():
    from fintrack.ui.kinematics.function_help import FUNCTION_HELP

    assert _readme_function_rows() == [(h.signature, h.returns, h.example) for h in FUNCTION_HELP]


# --- library dialog ------------------------------------------------------------------------------------------------


def test_library_dialog_shows_name_formulas_and_note(qtbot):
    lib = library()
    dialog = LibraryDialog(lib)
    qtbot.addWidget(dialog)
    dialog.select(6)
    entry = lib[6]
    shown = (dialog.name_label.text(), dialog.formula_text.toPlainText(), dialog.description_label.text())
    assert shown == (entry.title, "\n".join(d.text for d in entry.definitions), entry.description)


def test_library_dialog_never_mentions_the_thesis(qtbot):
    from PySide6.QtWidgets import QLabel

    dialog = LibraryDialog(library())
    qtbot.addWidget(dialog)
    texts = []
    for i in range(len(library())):
        dialog.select(i)
        texts += [w.text() for w in dialog.findChildren(QLabel)]
    assert ([t for t in texts if "thesis" in t.lower()], hasattr(dialog, "thesis_label")) == ([], False)
