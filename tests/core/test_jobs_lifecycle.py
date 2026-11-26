"""Lifecycle and robustness tests for JobRunner: child processes, shutdown, parent death, error paths."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from fintrack.core.jobs import JobRunner, JobStatus

import job_helpers

TIMEOUT = 60


def test_job_can_start_child_process():
    runner = JobRunner()
    runner.submit("spawn", job_helpers.spawn_child)
    assert runner.wait(TIMEOUT) is JobStatus.DONE
    assert runner.result() == 0


def test_shutdown_terminates_job_ignoring_cancel():
    runner = JobRunner()
    runner.submit("sleep", job_helpers.ignore_cancel_sleep)
    time.sleep(1)
    pid = runner._proc.pid
    start = time.monotonic()
    runner.shutdown(timeout=1)
    assert time.monotonic() - start < 10
    assert runner.status is not JobStatus.RUNNING
    assert not _pid_alive(pid)


def test_shutdown_when_idle_is_noop():
    runner = JobRunner()
    runner.shutdown()
    assert runner.status is JobStatus.IDLE


def _pid_alive(pid: int) -> bool:
    if sys.platform != "win32":
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True
    import ctypes

    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    code = ctypes.c_ulong()
    kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
    kernel32.CloseHandle(handle)
    return code.value == 259  # STILL_ACTIVE


def test_child_exits_when_parent_dies(tmp_path):
    hb, pidfile = tmp_path / "hb.txt", tmp_path / "pid.txt"
    tests_dir = str(Path(__file__).resolve().parents[1])
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    script = tmp_path / "parent.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import os, sys, time
            sys.path[:0] = [{tests_dir!r}, {src_dir!r}]
            import job_helpers
            from fintrack.core.jobs import JobRunner

            if __name__ == "__main__":
                runner = JobRunner()
                runner.submit("hb", job_helpers.heartbeat, {str(hb)!r}, {str(pidfile)!r})
                deadline = time.time() + 40
                while not os.path.exists({str(hb)!r}) and time.time() < deadline:
                    time.sleep(0.1)
                time.sleep(1)
                os._exit(0)
            """
        )
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([tests_dir, src_dir]))
    subprocess.run([sys.executable, str(script)], env=env, timeout=TIMEOUT, check=True)
    pid = int(pidfile.read_text())

    def stable_for(seconds):
        before = hb.read_text()
        time.sleep(seconds)
        return hb.read_text() == before

    deadline = time.monotonic() + 25
    while time.monotonic() < deadline and not stable_for(1.5):
        pass
    assert stable_for(1.5), "heartbeat still changing after the parent died"
    assert not _pid_alive(pid)


def test_unpicklable_exception_fails_with_traceback():
    runner = JobRunner()
    runner.submit("x", job_helpers.raise_unpicklable)
    assert runner.wait(TIMEOUT) is JobStatus.FAILED
    with pytest.raises(RuntimeError, match="Traceback"):
        runner.result()


def test_unpicklable_result_fails():
    runner = JobRunner()
    runner.submit("x", job_helpers.return_unpicklable)
    assert runner.wait(TIMEOUT) is JobStatus.FAILED
    with pytest.raises(RuntimeError):
        runner.result()


def test_killed_child_fails_with_exit_code():
    runner = JobRunner()
    runner.submit("x", job_helpers.exit_hard)
    assert runner.wait(TIMEOUT) is JobStatus.FAILED
    with pytest.raises(RuntimeError, match="code 7"):
        runner.result()


def test_result_when_idle_raises():
    with pytest.raises(RuntimeError):
        JobRunner().result()


def test_cancel_after_done_is_noop():
    runner = JobRunner()
    runner.submit("add", job_helpers.add, 1, 2)
    assert runner.wait(TIMEOUT) is JobStatus.DONE
    runner.cancel()
    assert runner.status is JobStatus.DONE
    assert runner.result() == 3


def test_many_short_jobs_in_a_row():
    runner = JobRunner()
    for i in range(30):
        runner.submit("add", job_helpers.add, i, 1)
        assert runner.wait(TIMEOUT) is JobStatus.DONE
        assert runner.result() == i + 1


def test_normal_interpreter_exit_cancels_running_job(tmp_path):
    hb, pidfile = tmp_path / "hb.txt", tmp_path / "pid.txt"
    tests_dir = str(Path(__file__).resolve().parents[1])
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    script = tmp_path / "parent_normal.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import os, sys, time
            sys.path[:0] = [{tests_dir!r}, {src_dir!r}]
            import job_helpers
            from fintrack.core.jobs import JobRunner

            def main():
                runner = JobRunner()
                runner.submit("hb", job_helpers.coop_heartbeat, {str(hb)!r}, {str(pidfile)!r})
                deadline = time.time() + 40
                while not os.path.exists({str(hb)!r}) and time.time() < deadline:
                    time.sleep(0.1)

            if __name__ == "__main__":
                main()  # returns normally: interpreter exit must cancel the job, not wait for it
            """
        )
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([tests_dir, src_dir]))
    start = time.monotonic()
    subprocess.run([sys.executable, str(script)], env=env, timeout=90, check=True)
    assert time.monotonic() - start < 20
    assert not _pid_alive(int(pidfile.read_text()))


def test_outcome_that_fails_to_unpickle_in_parent_is_a_failure():
    runner = JobRunner()
    runner.submit("x", job_helpers.return_fails_to_unpickle)
    assert runner.wait(TIMEOUT) is JobStatus.FAILED
    assert runner.status is JobStatus.FAILED  # polling again does not raise
    with pytest.raises(RuntimeError, match="unpickled"):
        runner.result()


def test_failed_start_leaves_runner_usable():
    """Review I1: a job that cannot be started (unpicklable target) raises its own error and leaves the runner idle."""
    import job_helpers
    from fintrack.core.jobs import JobRunner, JobStatus

    runner = JobRunner()
    with pytest.raises(Exception) as excinfo:
        runner.submit("x", lambda p, c: 1)
    assert not isinstance(excinfo.value, AssertionError)
    assert runner.status is JobStatus.IDLE
    runner.submit("add", job_helpers.add, 2, 3)
    assert runner.wait(60) is JobStatus.DONE
    assert runner.result() == 5
