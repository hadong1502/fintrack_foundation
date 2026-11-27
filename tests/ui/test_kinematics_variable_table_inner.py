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
