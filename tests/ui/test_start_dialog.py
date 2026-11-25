"""Acceptance tests for the start dialog (ticket #3; #1 user story: create or open a project)."""

from __future__ import annotations

from PySide6.QtWidgets import QDialog

from fintrack.core import PROJECT_FILE, Project
from fintrack.ui.start_dialog import StartDialog


def _make_dialog(qtbot):
    # Built inside each test (not a fixture) so a stub failure is reported as a test failure.
    dialog = StartDialog()
    qtbot.addWidget(dialog)
    return dialog


def test_create_project_accepts_dialog(qtbot, tmp_path):
    dialog = _make_dialog(qtbot)
    assert dialog.create_project(tmp_path / "p") is True
    assert dialog.result() == QDialog.DialogCode.Accepted


def test_create_project_writes_project_file(qtbot, tmp_path):
    dialog = _make_dialog(qtbot)
    dialog.create_project(tmp_path / "p")
    assert (tmp_path / "p" / PROJECT_FILE).exists()


def test_open_project_accepts_dialog(qtbot, tmp_path):
    Project.create(tmp_path / "p")
    dialog = _make_dialog(qtbot)
    assert dialog.open_project(tmp_path / "p") is True
    assert dialog.result() == QDialog.DialogCode.Accepted


def test_open_non_project_returns_false(qtbot, tmp_path):
    (tmp_path / "empty").mkdir()
    dialog = _make_dialog(qtbot)
    assert dialog.open_project(tmp_path / "empty") is False


def test_open_non_project_shows_error(qtbot, tmp_path):
    (tmp_path / "empty").mkdir()
    dialog = _make_dialog(qtbot)
    dialog.open_project(tmp_path / "empty")
    assert dialog.error_label.text() != ""


def test_open_non_project_stays_open(qtbot, tmp_path):
    (tmp_path / "empty").mkdir()
    dialog = _make_dialog(qtbot)
    dialog.open_project(tmp_path / "empty")
    assert dialog.result() != QDialog.DialogCode.Accepted


def test_create_where_project_exists_returns_false(qtbot, tmp_path):
    Project.create(tmp_path / "p")
    dialog = _make_dialog(qtbot)
    assert dialog.create_project(tmp_path / "p") is False


def test_create_where_project_exists_shows_error(qtbot, tmp_path):
    Project.create(tmp_path / "p")
    dialog = _make_dialog(qtbot)
    dialog.create_project(tmp_path / "p")
    assert dialog.error_label.text() != ""
