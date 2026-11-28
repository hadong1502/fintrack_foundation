"""Fix round 1 tests for ticket #23 task 3: kept-rows reporting, stale message, signal count."""

from __future__ import annotations

from fintrack.core import Project
from fintrack.core.kinematics import library

WAIT = 5000
KEPT = "Kept your existing rows: phi, Phi."


def _table(qtbot, tmp_path):
    from fintrack.ui import MainWindow

    window = MainWindow(Project.create(tmp_path / "p"))
    qtbot.addWidget(window)
    return window.kinematics_tab.table





def test_rows_repeated_within_a_batch_are_added_once_and_not_reported(qtbot, tmp_path):
    table = _table(qtbot, tmp_path)
    a, b = library()[7], library()[8]  # Mid-tail and Distal-tail theta both repeat the theta row
    texts = [d.text for d in a.definitions] + [d.text for d in b.definitions]
    n0 = table.row_count()
    skipped = table.add_library_entries([a, b])
    rows = [table.row_text(i) for i in range(n0, table.row_count())]
    assert texts[0] == texts[2]
    assert (skipped, table.library_message.text(), rows) == ([], "", list(dict.fromkeys(texts)))


def test_library_message_clears_on_the_next_row_change(qtbot, tmp_path):
    table = _table(qtbot, tmp_path)
    table.add_library_entries([library()[3]])
    table.choose_library_entries = lambda entries: [entries[3]]
    table.library_button.click()
    shown = table.library_message.text()
    table.add_row("x = 1")
    assert (shown, table.library_message.text()) == (KEPT, "")


def test_library_message_clears_on_edit(qtbot, tmp_path):
    table = _table(qtbot, tmp_path)
    table.add_library_entries([library()[3]])
    table.choose_library_entries = lambda entries: [entries[3]]
    table.library_button.click()
    table.set_row_text(table.row_count() - 1, "z = 2")
    assert table.library_message.text() == ""


def test_multi_entry_add_emits_one_variable_set_changed(qtbot, tmp_path):
    table = _table(qtbot, tmp_path)
    table.check_now()
    emitted = []
    table.variableSetChanged.connect(emitted.append)
    table.add_library_entries([library()[0], library()[3], library()[6]])
    qtbot.wait(table.CHECK_DELAY_MS * 3)
    assert len(emitted) == 1
