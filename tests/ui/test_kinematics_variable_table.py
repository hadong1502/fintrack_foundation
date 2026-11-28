"""Acceptance tests for ticket #20 (Kinematics: formula language), part of #16: the variable table in the Kinematics
tab of a real main window, checked live while the user types."""

from __future__ import annotations

import json

from fintrack.core import Project
from fintrack.core.kinematics import Definition, KinematicsState, PoseFileEntry, VariableSet
from fintrack.ui.kinematics import VariableTable

DEFAULTS = ["origin = p_sb", "v_ref = mid(p_eyeL, p_eyeR) - p_sb", "v_inv = -v_ref"]
THETA = "theta6 = angle(v_inv, p_t6 - p_sb)"
FAMILY = "theta[i] = angle(v_inv, p_t[i] - p_sb) for i = 1..9"


def _open(qtbot, project):
    from fintrack.ui import MainWindow

    window = MainWindow(project)
    qtbot.addWidget(window)
    return window


def _window(qtbot, tmp_path):
    return _open(qtbot, Project.create(tmp_path / "p"))


def _table(qtbot, tmp_path):
    return _window(qtbot, tmp_path).kinematics_tab.table


def _texts(table):
    return [table.row_text(i) for i in range(table.row_count())]


def _bad_file(tmp_path):
    bad = tmp_path / "bad.fintrack-vars"
    bad.write_text(json.dumps({"format": "other"}), encoding="utf-8")
    return bad


def test_tab_table_is_variable_table(qtbot, tmp_path):
    assert isinstance(_table(qtbot, tmp_path), VariableTable)


def test_starts_with_three_reference_frame_rows(qtbot, tmp_path):
    assert _table(qtbot, tmp_path).row_count() == 3


def test_starts_with_reference_frame_default_texts(qtbot, tmp_path):
    assert _texts(_table(qtbot, tmp_path)) == DEFAULTS


def test_starts_with_every_reference_frame_row_ok(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    assert [t.status_text(i) for i in range(3)] == ["✓"] * 3


def test_status_is_not_ok_right_after_typing(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.add_row()
    t.set_row_text(3, THETA)
    assert t.status_text(3) != "✓"


def test_status_is_ok_after_typing_pause(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.add_row()
    t.set_row_text(3, THETA)
    qtbot.waitUntil(lambda: t.status_text(3) == "✓", timeout=3000)


def test_type_is_angle_after_typing_pause(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.add_row()
    t.set_row_text(3, THETA)
    qtbot.waitUntil(lambda: t.status_text(3) == "✓", timeout=3000)
    assert t.type_text(3) == "angle"


def test_unit_is_deg_after_typing_pause(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.add_row()
    t.set_row_text(3, THETA)
    qtbot.waitUntil(lambda: t.status_text(3) == "✓", timeout=3000)
    assert t.unit_text(3) == "deg"


def test_error_message_in_status(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.add_row()
    t.set_row_text(3, "x = p_t6 + p_sb")
    t.check_now()
    assert t.status_text(3) == "can't add two points; did you mean mid(p_t6, p_sb) or p_t6 - p_sb?"


def test_error_row_has_empty_type_text(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.add_row()
    t.set_row_text(3, "x = p_t6 + p_sb")
    t.check_now()
    assert t.type_text(3) == ""


def test_family_type_text(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.add_row()
    t.set_row_text(3, FAMILY)
    t.check_now()
    assert t.type_text(3) == "angle ×9"


def test_pinned_row_cannot_be_deleted(qtbot, tmp_path):
    assert _table(qtbot, tmp_path).delete_row(0) is False


def test_refused_delete_keeps_row_count(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.delete_row(0)
    assert t.row_count() == 3


def test_add_row_returns_index_of_new_row(qtbot, tmp_path):
    assert _table(qtbot, tmp_path).add_row("a = 1") == 3


def test_add_row_selects_new_row(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.add_row("a = 1")
    assert t.selected_row() == 3


def test_move_row_up_swaps_two_added_rows(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.add_row("a = 1")
    t.add_row("b = 2")
    t.move_row(4, -1)
    assert _texts(t)[3:] == ["b = 2", "a = 1"]


def test_move_row_up_reports_success(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.add_row("a = 1")
    t.add_row("b = 2")
    assert t.move_row(4, -1) is True


def test_move_row_across_pinned_row_is_refused(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.add_row("a = 1")
    assert t.move_row(3, -1) is False


def test_move_pinned_row_is_refused(qtbot, tmp_path):
    assert _table(qtbot, tmp_path).move_row(1, 1) is False


def test_delete_added_row_removes_it(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.add_row("a = 1")
    t.add_row("b = 2")
    t.delete_row(4)
    assert _texts(t)[3:] == ["a = 1"]


def test_delete_added_row_reports_success(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.add_row("a = 1")
    assert t.delete_row(3) is True


def test_variable_set_persists_across_reopen(qtbot, tmp_path):
    window = _window(qtbot, tmp_path)
    t = window.kinematics_tab.table
    t.add_row("a = 1")
    t.check_now()
    window.close()
    window.project.close()
    reopened = _open(qtbot, Project.open(tmp_path / "p"))
    assert _texts(reopened.kinematics_tab.table) == DEFAULTS + ["a = 1"]


def test_saving_keeps_pose_files(qtbot, tmp_path):
    project = Project.create(tmp_path / "p")
    entry = PoseFileEntry(path=tmp_path / "a.h5", source="external", fps=500.0)
    project.set_kinematics_state(KinematicsState(VariableSet.default(), (entry,)))
    t = _open(qtbot, project).kinematics_tab.table
    t.add_row("a = 1")
    t.check_now()
    assert project.kinematics_state().pose_files == (entry,)


def test_check_saves_variable_set_to_project(qtbot, tmp_path):
    project = Project.create(tmp_path / "p")
    t = _open(qtbot, project).kinematics_tab.table
    t.add_row("a = 1")
    t.check_now()
    names = ["Origin", "Reference vector", "Inverse reference vector"]  # the default Names
    expected = VariableSet(
        tuple(Definition(x, pinned=True, label=n) for x, n in zip(DEFAULTS, names)) + (Definition("a = 1"),)
    )
    assert project.kinematics_state().variable_set == expected


def test_save_and_load_file_restores_saved_texts(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.add_row("a = 1")
    path = tmp_path / "set.fintrack-vars"
    t.save_to(path)
    t.set_row_text(3, "a = 2")
    t.add_row("b = 3")
    t.load_from(path)
    assert _texts(t) == DEFAULTS + ["a = 1"]


def test_load_from_good_file_returns_true(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    path = tmp_path / "set.fintrack-vars"
    t.save_to(path)
    assert t.load_from(path) is True


def test_load_bad_file_returns_false(qtbot, tmp_path):
    assert _table(qtbot, tmp_path).load_from(_bad_file(tmp_path)) is False


def test_load_bad_file_shows_message_in_error_label(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.load_from(_bad_file(tmp_path))
    assert t.error_label.text() == "This file isn't a fintrack variable set."


def test_load_bad_file_keeps_set(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.add_row("a = 1")
    t.load_from(_bad_file(tmp_path))
    assert _texts(t) == DEFAULTS + ["a = 1"]


def test_selection_signal_carries_selected_name(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.select_row(1)
    with qtbot.waitSignal(t.selectionChanged, timeout=1000) as blocker:
        t.select_row(0)
    assert blocker.args == ["origin"]


def test_selected_name_is_name_of_selected_row(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.select_row(1)
    assert t.selected_name() == "v_ref"


def test_library_button_is_enabled_without_placeholder_tooltip(qtbot, tmp_path):
    button = _table(qtbot, tmp_path).library_button
    assert (button.isEnabled(), button.toolTip()) == (True, "")


def test_variable_set_changed_signal_has_one_check_per_row(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    with qtbot.waitSignal(t.variableSetChanged, timeout=1000) as blocker:
        t.check_now()
    assert len(blocker.args[0].checks) == t.row_count()
