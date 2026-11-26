"""Spec-review fix I4 (#1): one fintrack instance per project. Opening a project writes <project>/.fintrack.lock
(pid, host, time); another live process holding it makes Project.open raise ProjectLockedError. A stale lock (dead
pid) is taken over. The same process may open the project again (re-entrant). Project.close() releases it."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys

import pytest

from fintrack.core import FintrackError, Project, ProjectError, ProjectLockedError
from fintrack.core.project import LOCK_FILE

LOCKED_MESSAGE = "This project is open in another fintrack window."


@pytest.fixture
def folder(tmp_path):
    project = Project.create(tmp_path / "proj")
    project.close()
    return project.folder


@pytest.fixture
def live_child():
    """A sleeping child process: a live pid that is not this process."""
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        yield child.pid
    finally:
        child.kill()
        child.wait()


@pytest.fixture
def dead_pid():
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def _write_lock(folder, pid, host=None):
    (folder / LOCK_FILE).write_text(
        json.dumps({"pid": pid, "host": host or socket.gethostname(), "time": "2026-11-26T10:00:00"}),
        encoding="utf-8",
    )


def _lock(folder) -> dict:
    return json.loads((folder / LOCK_FILE).read_text(encoding="utf-8"))


def test_opening_a_project_writes_the_lock_file(folder):
    project = Project.open(folder)
    try:
        lock = _lock(folder)
        assert lock["pid"] == os.getpid() and lock["host"] == socket.gethostname() and lock["time"]
    finally:
        project.close()


def test_creating_a_project_writes_the_lock_file(tmp_path):
    project = Project.create(tmp_path / "new")
    try:
        assert _lock(project.folder)["pid"] == os.getpid()
    finally:
        project.close()


def test_a_live_foreign_lock_refuses_to_open(folder, live_child):
    _write_lock(folder, live_child)
    with pytest.raises(ProjectLockedError) as caught:
        Project.open(folder)
    assert LOCKED_MESSAGE in str(caught.value)
    assert isinstance(caught.value, FintrackError) and isinstance(caught.value, ProjectError)
    assert _lock(folder)["pid"] == live_child  # the other instance keeps its lock


def test_a_stale_lock_of_a_dead_process_is_taken_over(folder, dead_pid):
    _write_lock(folder, dead_pid)
    project = Project.open(folder)
    try:
        assert _lock(folder)["pid"] == os.getpid()
    finally:
        project.close()


def test_an_unreadable_lock_file_is_taken_over(folder):
    (folder / LOCK_FILE).write_text("not json", encoding="utf-8")
    project = Project.open(folder)
    try:
        assert _lock(folder)["pid"] == os.getpid()
    finally:
        project.close()


def test_the_same_process_may_open_the_project_twice(folder):
    first = Project.open(folder)
    second = Project.open(folder)
    first.close()
    assert (folder / LOCK_FILE).is_file()  # the second instance still holds it
    second.close()
    assert not (folder / LOCK_FILE).exists()


def test_close_releases_the_lock_and_is_idempotent(folder):
    project = Project.open(folder)
    project.close()
    project.close()
    assert not (folder / LOCK_FILE).exists()


def test_close_never_removes_another_process_lock(folder, live_child):
    project = Project.open(folder)
    _write_lock(folder, live_child)  # e.g. the other instance took over after this one was thought gone
    project.close()
    assert _lock(folder)["pid"] == live_child


def test_open_without_lock_reads_a_project_another_process_holds(folder, live_child):
    """The background job process (fine-tune) only reads the project the app has open."""
    _write_lock(folder, live_child)
    project = Project.open(folder, lock=False)
    project.close()
    assert project.videos() == [] and _lock(folder)["pid"] == live_child


def test_the_fine_tune_job_opens_the_project_without_taking_the_lock(folder, live_child, monkeypatch, tmp_path):
    from fintrack.core import finetune

    _write_lock(folder, live_child)
    seen = {}

    class _Library:
        def __init__(self, root):
            pass

        def get(self, name):
            return name

    def fake_fine_tune(project, parent, library, settings, progress, cancel, device):
        seen["project"] = project
        return "result"

    monkeypatch.setattr(finetune, "fine_tune", fake_fine_tune)
    monkeypatch.setattr("fintrack.core.models.ModelLibrary", _Library)
    out = finetune.run_fine_tune(None, None, str(folder), "base", str(tmp_path / "lib"), settings=None)
    assert out == "result" and seen["project"].folder == folder
    assert _lock(folder)["pid"] == live_child
