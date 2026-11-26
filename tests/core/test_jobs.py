"""Acceptance tests for JobRunner (ticket #12, "Jobs"): one background job at a time, in a separate process."""

from __future__ import annotations

import os
import time

import pytest

from fintrack.core.errors import JobBusyError
from fintrack.core.jobs import JobRunner, JobStatus

import job_helpers

TIMEOUT = 60  # generous: spawning a process imports numpy/fintrack on a slow machine


def _poll(predicate, timeout=TIMEOUT):
    """Poll until predicate() is truthy or the deadline passes; return the last value."""
    deadline = time.monotonic() + timeout
    value = predicate()
    while not value and time.monotonic() < deadline:
        time.sleep(0.02)
        value = predicate()
    return value


def test_idle_initially():
    runner = JobRunner()
    assert runner.status is JobStatus.IDLE
    assert runner.progress is None


def test_runs_and_returns():
    runner = JobRunner()
    runner.submit("add", job_helpers.add, 2, 3)
    assert runner.wait(TIMEOUT) is JobStatus.DONE
    assert runner.result() == 5
    assert runner.name == "add"


def test_runs_in_separate_process():
    runner = JobRunner()
    runner.submit("pid", job_helpers.pid)
    assert runner.wait(TIMEOUT) is JobStatus.DONE
    assert runner.result() != os.getpid()


def test_progress_reported():
    runner = JobRunner()
    runner.submit("count", job_helpers.slow_count, 5, 0.2)
    try:
        assert _poll(lambda: runner.progress is not None and 0 < runner.progress.fraction < 1)
    finally:
        runner.wait(TIMEOUT)
    assert runner.wait(TIMEOUT) is JobStatus.DONE
    assert runner.progress.fraction == 1.0


def test_second_job_refused_while_running():
    runner = JobRunner()
    runner.submit("count", job_helpers.slow_count, 20, 0.1)
    try:
        with pytest.raises(JobBusyError):
            runner.submit("x", job_helpers.add, 1, 1)
        assert runner.wait(TIMEOUT) is JobStatus.DONE
        runner.submit("x", job_helpers.add, 1, 1)
        assert runner.wait(TIMEOUT) is JobStatus.DONE
    finally:
        runner.cancel()
        runner.wait(TIMEOUT)


def test_cancel_stops_job():
    runner = JobRunner()
    runner.submit("count", job_helpers.slow_count, 200, 0.05)
    try:
        assert _poll(lambda: runner.progress is not None)
        runner.cancel()
        assert runner.wait(TIMEOUT) is JobStatus.CANCELLED
        assert 0 < runner.result() < 200
    finally:
        runner.cancel()
        runner.wait(TIMEOUT)


def test_failure_reraised():
    runner = JobRunner()
    runner.submit("boom", job_helpers.boom)
    assert runner.wait(TIMEOUT) is JobStatus.FAILED
    with pytest.raises(ValueError, match="boom"):
        runner.result()


def test_cancel_when_idle_is_noop():
    runner = JobRunner()
    runner.cancel()
    assert runner.status is JobStatus.IDLE


def test_loss_messages_are_never_dropped():
    runner = JobRunner()
    runner.submit("burst", job_helpers.loss_burst, 100, 0.001)
    assert runner.wait(TIMEOUT) is JobStatus.DONE
    losses = [p.loss for p in runner.progress_log if p.loss is not None]
    assert (len(losses), runner.progress.message) == (100, "it 99")


def test_held_message_is_flushed_after_silence_before_job_ends():
    runner = JobRunner()
    runner.submit("quiet", job_helpers.one_then_silence, 3.0)
    try:
        assert _poll(lambda: any(p.message == "held" for p in runner.progress_log), timeout=2.5)
        assert runner.status is JobStatus.RUNNING
    finally:
        runner.wait(TIMEOUT)


def test_progress_log_is_reset_on_submit_and_in_order():
    runner = JobRunner()
    runner.submit("count", job_helpers.slow_count, 3, 0.15)
    assert runner.wait(TIMEOUT) is JobStatus.DONE
    first = [p.message for p in runner.progress_log]
    runner.submit("add", job_helpers.add, 1, 1)
    assert (first, runner.progress_log) == (["step 1", "step 2", "step 3"], [])
    runner.wait(TIMEOUT)
