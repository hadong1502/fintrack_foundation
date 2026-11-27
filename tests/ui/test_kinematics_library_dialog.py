"""Acceptance tests for ticket #23 task 3 (Kinematics: variable library), part of #16: the "From library..." dialog
and the variable table's library buttons."""

from __future__ import annotations

from kinematics_pose_helpers import write_dlc

from fintrack.core import Project
from fintrack.core.kinematics import library
from fintrack.ui.kinematics import LibraryDialog

WAIT = 5000
OK = "✓"
USER_THETA = "theta[i] = angle(v_inv, p_t[i] - p_sb) for i = 1..5"


def _window(qtbot, tmp_path):
    from fintrack.ui import MainWindow

    window = MainWindow(Project.create(tmp_path / "p"))
    qtbot.addWidget(window)
    return window


def _table(qtbot, tmp_path):
    return _window(qtbot, tmp_path).kinematics_tab.table


def _settled(qtbot, table, row):
    qtbot.waitUntil(lambda: table.status_text(row) not in ("", "…"), timeout=WAIT)


def test_dialog_lists_every_entry_unchecked(qtbot):
    # #16 user story: the library lists every entry, nothing chosen up front
    lib = library()
    dialog = LibraryDialog(lib)
    qtbot.addWidget(dialog)
    texts = [dialog.entry_list.item(i).text() for i in range(dialog.entry_list.count())]
    assert (texts, dialog.chosen()) == ([e.title for e in lib], [])


def test_dialog_shows_formula_description_and_note(qtbot):
    # #16 user story: selecting an entry shows its definitions, description and thesis note
    lib = library()
    entry = lib[6]  # D_i
    dialog = LibraryDialog(lib)
    qtbot.addWidget(dialog)
    dialog.select(6)
    shown = (
        all(d.text in dialog.formula_text.toPlainText() for d in entry.definitions),
        dialog.description_label.text(),
        dialog.thesis_label.text(),
    )
    assert shown == (True, entry.description, entry.thesis_note)


def test_chosen_follows_checks_in_library_order(qtbot):
    # checks are returned in library order, not in the order they were ticked
    lib = library()
    dialog = LibraryDialog(lib)
    qtbot.addWidget(dialog)
    dialog.set_checked(7, True)
    dialog.set_checked(0, True)
    assert dialog.chosen() == [lib[0], lib[7]]


def test_library_button_adds_rows(qtbot, tmp_path):
    # the button adds the chosen entry's definitions as rows (L then D), selects the last one
    table = _table(qtbot, tmp_path)
    n0 = table.row_count()
    table.choose_library_entries = lambda entries: [entries[6]]
    table.library_button.click()
    d = library()[6].definitions
    qtbot.waitUntil(lambda: table.row_count() == n0 + 2 and table.status_text(n0 + 1) == OK, timeout=WAIT)
    rows = (table.row_text(n0), table.row_text(n0 + 1), table.status_text(n0), table.status_text(n0 + 1),
            table.selected_name())
    assert rows == (d[0].text, d[1].text, OK, OK, "D")


def test_added_rows_are_editable_and_evaluate(qtbot, tmp_path):
    # #16: library rows are ordinary rows, so they plot and can be edited
    tab = _window(qtbot, tmp_path).kinematics_tab
    tab.files_panel.ask_fps = lambda p: 100.0
    path = write_dlc(tmp_path / "fishA.h5")
    tab.files_panel.add_files([path])
    tab.files_panel.set_ticked(path, True)
    n0 = tab.table.row_count()
    tab.table.add_library_entries([library()[0]])
    tab.table.check_now()
    tab.table.select_row(n0)
    qtbot.waitUntil(lambda: len(tab.plot.curve_labels()) == 9, timeout=WAIT)
    tab.table.set_row_text(n0, "theta[i] = angle(v_inv, p_t[i] - p_sb) for i = 1..3")
    tab.table.check_now()
    qtbot.waitUntil(lambda: len(tab.plot.curve_labels()) == 3, timeout=WAIT)


def test_cancel_adds_nothing(qtbot, tmp_path):
    table = _table(qtbot, tmp_path)
    n0 = table.row_count()
    asked = []
    table.choose_library_entries = lambda entries: asked.append(len(entries))  # returns None, like Cancel
    table.library_button.click()
    assert (asked, table.row_count()) == ([len(library())], n0)


def test_adding_twice_adds_nothing_new(qtbot, tmp_path):
    # the second add skips both rows already defined (phi, Phi) and reports their names
    table = _table(qtbot, tmp_path)
    entry = library()[3]  # Phi_i
    table.add_library_entries([entry])
    n1 = table.row_count()
    skipped = table.add_library_entries([entry])
    assert (skipped, table.row_count()) == (["phi", "Phi"], n1)


def test_skipped_names_are_reported_in_library_message(qtbot, tmp_path):
    # the button reports kept rows in the neutral library_message label (controller ruling)
    table = _table(qtbot, tmp_path)
    table.add_library_entries([library()[3]])
    table.choose_library_entries = lambda entries: [entries[3]]
    table.library_button.click()
    assert table.library_message.text() == "Kept your existing rows: phi, Phi."


def test_existing_dependency_is_kept_and_new_row_shows_error(qtbot, tmp_path):
    # review focus 1: the user's own theta row stays; the new theta_distal row shows its ordinary error
    table = _table(qtbot, tmp_path)
    row = table.add_row(USER_THETA)
    table.check_now()
    n1 = table.row_count()
    skipped = table.add_library_entries([library()[8]])
    last = table.row_count() - 1
    _settled(qtbot, table, last)
    result = (skipped, table.row_text(row), table.row_count() - n1, table.status_text(last) != OK,
              "theta" in table.status_text(last))
    assert result == (["theta"], USER_THETA, 1, True, True)
