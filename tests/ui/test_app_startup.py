"""Inner-loop tests for app start-up (no event loop)."""

from __future__ import annotations

from fintrack.app import _start
from fintrack.core import Project


def test_start_without_argument_gives_dialog(qtbot):
    project, dialog = _start(None)
    qtbot.addWidget(dialog)
    assert project is None and dialog.error_label.text() == ""


def test_start_with_project_folder_opens_it(qtbot, tmp_path):
    Project.create(tmp_path / "p")
    project, dialog = _start(str(tmp_path / "p"))
    assert project is not None and dialog is None


def test_start_with_bad_folder_shows_error_in_dialog(qtbot, tmp_path):
    (tmp_path / "empty").mkdir()
    project, dialog = _start(str(tmp_path / "empty"))
    qtbot.addWidget(dialog)
    assert project is None and dialog.error_label.text() != ""
