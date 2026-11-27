"""Inner tests for the variable table (ticket #20, task 4): behaviour beyond the acceptance tests."""

from __future__ import annotations

from fintrack.core import Project


def _table(qtbot, tmp_path):
    from fintrack.ui import MainWindow

    window = MainWindow(Project.create(tmp_path / "p"))
    qtbot.addWidget(window)
    return window.kinematics_tab.table


def test_save_into_missing_folder_reports_in_error_label(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    assert t.save_to(tmp_path / "no_such_dir" / "set.fintrack-vars") is False
    assert t.error_label.text().startswith("Couldn't save the variable set: ")


def test_successful_save_returns_true_and_clears_error(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.save_to(tmp_path / "no_such_dir" / "set.fintrack-vars")
    assert t.save_to(tmp_path / "set.fintrack-vars") is True
    assert t.error_label.text() == ""


def test_save_button_into_missing_folder_does_not_raise(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.ask_save_path = lambda: tmp_path / "no_such_dir" / "set.fintrack-vars"
    t.save_button.click()
    assert t.error_label.text().startswith("Couldn't save the variable set: ")


def test_add_row_keeps_existing_statuses_immediately(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.add_row()
    assert [t.status_text(i) for i in range(3)] == ["✓"] * 3


def test_add_row_leads_to_check_of_every_row(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.add_row()
    qtbot.waitUntil(lambda: t.status_text(3) not in ("", "…"), timeout=3000)
    assert [t.status_text(i) for i in range(3)] == ["✓"] * 3
    assert t.status_text(3) != "✓"


def test_delete_row_keeps_remaining_statuses_immediately(qtbot, tmp_path):
    t = _table(qtbot, tmp_path)
    t.add_row("a = 1")
    t.check_now()
    t.add_row("b = 2")
    t.delete_row(4)
    assert [t.status_text(i) for i in range(4)] == ["✓"] * 4


def test_project_save_failure_is_shown_and_check_still_completes(qtbot, tmp_path, monkeypatch):
    t = _table(qtbot, tmp_path)

    def boom(state):
        raise OSError("disk full")

    monkeypatch.setattr(t.project, "set_kinematics_state", boom)
    t.add_row("a = 1")
    with qtbot.waitSignal(t.variableSetChanged, timeout=3000):
        t.check_now()
    assert t.error_label.text() == "Couldn't save the project: disk full"
    assert t.status_text(3) == "✓"
