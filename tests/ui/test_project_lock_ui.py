"""Spec-review fix I4 (#1) in the UI: a project open in another live fintrack process is refused with the lock
message in the start dialog; closing the main window releases the lock."""

from __future__ import annotations

import json
import socket
import subprocess
import sys

import pytest

from fintrack.app import _start
from fintrack.core import Project
from fintrack.core.project import lock_file
from fintrack.ui import MainWindow
from fintrack.ui.start_dialog import StartDialog

LOCKED_MESSAGE = "This project is open in another fintrack window."


@pytest.fixture
def locked_folder(tmp_path):
    project = Project.create(tmp_path / "proj")
    project.close()
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    lock_file(project.folder).parent.mkdir(parents=True, exist_ok=True)
    lock_file(project.folder).write_text(
        json.dumps({"pid": child.pid, "host": socket.gethostname(), "time": "2026-11-26T10:00:00"}), encoding="utf-8"
    )
    try:
        yield project.folder
    finally:
        child.kill()
        child.wait()


def test_start_dialog_shows_the_lock_message(qtbot, locked_folder):
    dialog = StartDialog()
    qtbot.addWidget(dialog)
    assert dialog.open_project(locked_folder) is False
    assert LOCKED_MESSAGE in dialog.error_label.text() and dialog.project is None


def test_opening_from_the_command_line_shows_the_lock_message(qtbot, locked_folder):
    project, dialog = _start(str(locked_folder))
    qtbot.addWidget(dialog)
    assert project is None and LOCKED_MESSAGE in dialog.error_label.text()


def test_closing_the_main_window_releases_the_lock(qtbot, tmp_path):
    project = Project.create(tmp_path / "proj")
    window = MainWindow(project)  # deletes itself on close, so not handed to qtbot
    window.show()
    assert lock_file(project.folder).is_file()
    window.close()
    assert not lock_file(project.folder).exists()
