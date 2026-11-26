"""Spec-review fix I4 (#1): one fintrack instance per project. Opening a project writes a lock file (pid, host, time,
project path) in the per-user lock folder, settings_path().parent / "locks" / <sha1(normcase(resolved project
folder))[:16]>.lock (controller ruling: nothing is added to the project folder). Another live process holding it
makes Project.open raise ProjectLockedError. A stale lock (dead pid) is taken over. The same process may open the
project again (re-entrant). Project.close() releases it. Tests are isolated by conftest's FINTRACK_SETTINGS."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys

import pytest

from fintrack.core import FintrackError, Project, ProjectError, ProjectLockedError
import hashlib

from fintrack.core.project import PROJECT_FILE, lock_file
from fintrack.core.settings import settings_path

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
    lock_file(folder).parent.mkdir(parents=True, exist_ok=True)
    lock_file(folder).write_text(
        json.dumps({"pid": pid, "host": host or socket.gethostname(), "time": "2026-11-26T10:00:00"}),
        encoding="utf-8",
    )


def _lock(folder) -> dict:
    return json.loads(lock_file(folder).read_text(encoding="utf-8"))


def test_opening_a_project_writes_the_lock_file(folder):
    project = Project.open(folder)
    try:
        lock = _lock(folder)
        assert lock["pid"] == os.getpid() and lock["host"] == socket.gethostname() and lock["time"]
    finally:
        project.close()


def test_the_lock_file_lives_in_the_user_lock_folder_not_the_project(folder):
    project = Project.open(folder)
    try:
        key = hashlib.sha1(os.path.normcase(str(folder.resolve())).encode("utf-8")).hexdigest()[:16]
        assert lock_file(folder) == settings_path().parent / "locks" / f"{key}.lock"
        assert lock_file(folder).is_file() and _lock(folder)["project"] == str(folder.resolve())
        assert os.listdir(folder) == [PROJECT_FILE]
    finally:
        project.close()


def test_a_foreign_host_lock_refuses_to_open_and_says_how_to_clear_it(folder):
    _write_lock(folder, 4242, host="OTHER-PC")
    with pytest.raises(ProjectLockedError) as caught:
        Project.open(folder)
    assert "OTHER-PC" in str(caught.value) and str(lock_file(folder)) in str(caught.value)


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
    lock_file(folder).write_text("not json", encoding="utf-8")
    project = Project.open(folder)
    try:
        assert _lock(folder)["pid"] == os.getpid()
    finally:
        project.close()


def test_the_same_process_may_open_the_project_twice(folder):
    first = Project.open(folder)
    second = Project.open(folder)
    first.close()
    assert lock_file(folder).is_file()  # the second instance still holds it
    second.close()
    assert not lock_file(folder).exists()


def test_close_releases_the_lock_and_is_idempotent(folder):
    project = Project.open(folder)
    project.close()
    project.close()
    assert not lock_file(folder).exists()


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
