"""Background jobs: one long job (annotation run or fine-tune) at a time, in a separate process."""

from __future__ import annotations

import atexit
import multiprocessing
import multiprocessing.util  # noqa: F401  (see _shutdown_all: must be imported before our atexit hook)
import os
import pickle
import queue as _queue
import time
import threading
import traceback
from enum import Enum
from typing import Any, Callable

from fintrack.core.errors import JobBusyError
from fintrack.core.types import CancelToken, Progress

_PROGRESS_INTERVAL = 0.1  # seconds between progress messages
_IDLE_FLUSH = 0.5  # a held message goes out after this many seconds without a newer one
_WATCHDOG_POLL = 1.0  # child: seconds between parent-alive checks
_WATCHDOG_GRACE = 10.0  # child: seconds between asking to cancel and exiting when the parent died
_EXIT_GRACE = 30.0  # parent: seconds a finished job's process gets to exit (CUDA teardown can be slow)

# Runners with a live job process. Strong references on purpose: a runner dropped by its owner (e.g. a local
# variable going out of scope at exit) must still be shut down by the atexit hook.
_ACTIVE: set[JobRunner] = set()


class JobStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


class _EventCancelToken(CancelToken):
    """A CancelToken backed by a multiprocessing Event, so it works across processes."""

    def __init__(self, event) -> None:
        super().__init__()
        self._event = event

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()


class _ProgressReporter:
    """Child-side progress callback.

    Messages with a loss are always sent. Others are sent at most once per interval; the newest one is held and
    goes out before the next sent message, before the outcome (flush), or after _IDLE_FLUSH seconds of silence.
    """

    def __init__(self, q) -> None:
        self._q = q
        self._lock = threading.Lock()
        self._last_sent = float("-inf")
        self._pending: Progress | None = None
        self._pending_since = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __call__(self, progress: Progress) -> None:
        now = time.monotonic()
        with self._lock:
            if progress.loss is not None or now - self._last_sent >= _PROGRESS_INTERVAL:
                self._send_pending()
                self._last_sent = now
                self._q.put(("progress", progress))
                return
            self._pending = progress
            self._pending_since = now
            if self._thread is None:
                self._thread = threading.Thread(target=self._watch, daemon=True)
                self._thread.start()

    def _send_pending(self) -> None:  # call with the lock held
        if self._pending is not None:
            self._q.put(("progress", self._pending))
            self._pending = None

    def _watch(self) -> None:
        while not self._stop.wait(_PROGRESS_INTERVAL):
            with self._lock:
                if self._pending is not None and time.monotonic() - self._pending_since >= _IDLE_FLUSH:
                    self._send_pending()
                    self._last_sent = time.monotonic()

    def flush(self) -> None:
        self._stop.set()
        with self._lock:
            self._send_pending()


def _send_outcome(q, kind: str, payload: Any) -> None:
    """Put the outcome on the queue; pickle here so an unpicklable value cannot be lost in the feeder thread."""
    try:
        blob = pickle.dumps(payload)
    except Exception as err:  # noqa: BLE001
        kind = "failed"
        blob = pickle.dumps(RuntimeError(f"job outcome could not be pickled: {err}"))
    q.put(("outcome", kind, blob))


def _watch_parent(cancel_event) -> None:
    """Child-side watchdog: when the parent dies, ask the job to cancel, then exit after a grace period."""
    parent = multiprocessing.parent_process()
    if parent is None:
        return
    while parent.is_alive():
        time.sleep(_WATCHDOG_POLL)
    cancel_event.set()
    time.sleep(_WATCHDOG_GRACE)
    os._exit(1)


def _run_job(q, cancel_event, fn, args, kwargs) -> None:
    """Module-level (spawn-safe) entry point of the job process."""
    threading.Thread(target=_watch_parent, args=(cancel_event,), daemon=True).start()
    progress = _ProgressReporter(q)
    cancel = _EventCancelToken(cancel_event)
    try:
        value = fn(progress, cancel, *args, **kwargs)
    except BaseException as err:  # noqa: BLE001
        progress.flush()
        tb = traceback.format_exc()
        try:
            pickle.loads(pickle.dumps(err))
            payload: BaseException = err
        except Exception:  # noqa: BLE001
            payload = RuntimeError(f"{err}\n{tb}")
        _send_outcome(q, "failed", payload)
        return
    progress.flush()
    _send_outcome(q, "cancelled" if cancel.cancelled else "done", value)


class JobRunner:
    """One background job at a time. Runs `fn(progress, cancel)` in a separate process."""

    def __init__(self):
        self._ctx = multiprocessing.get_context("spawn")
        self._status = JobStatus.IDLE
        self._progress: Progress | None = None
        self._progress_log: list[Progress] = []
        self._name: str | None = None
        self._value: Any = None
        self._error: BaseException | None = None
        self._proc = None
        self._queue = None
        self._cancel_event = None

    def submit(self, name: str, fn: Callable[..., Any], *args, **kwargs) -> None:
        """JobBusyError if a job is running."""
        if self._poll() is JobStatus.RUNNING:
            raise JobBusyError(f"A job is already running: {self._name}")
        self._reap(block=True)
        self._name = name
        self._progress = None
        self._progress_log = []
        self._value = None
        self._error = None
        self._queue = self._ctx.Queue()
        self._cancel_event = self._ctx.Event()
        self._proc = self._ctx.Process(
            target=_run_job, args=(self._queue, self._cancel_event, fn, args, kwargs), daemon=False
        )
        self._status = JobStatus.RUNNING
        try:
            self._proc.start()
            _ACTIVE.add(self)
        except BaseException:
            # The process never started (e.g. the target cannot be pickled): drop it and leave the runner idle.
            q = self._queue
            self._status = JobStatus.IDLE
            self._proc = None
            self._queue = None
            self._cancel_event = None
            if q is not None:
                q.close()
                q.cancel_join_thread()
            raise

    # --- internals -------------------------------------------------------------------------

    def _drain(self) -> bool:
        """Read all queued messages without blocking; return True once the outcome has arrived."""
        got_outcome = False
        while self._queue is not None:
            try:
                msg = self._queue.get_nowait()
            except (_queue.Empty, OSError, EOFError):
                break
            if msg[0] == "progress":
                self._progress = msg[1]
                self._progress_log.append(msg[1])
            else:
                _, kind, blob = msg
                try:
                    payload = pickle.loads(blob)
                except Exception as err:  # noqa: BLE001
                    kind, payload = "failed", RuntimeError(f"job outcome could not be unpickled: {err!r}")
                if kind == "failed":
                    self._error = payload
                    self._status = JobStatus.FAILED
                else:
                    self._value = payload
                    self._status = JobStatus.DONE if kind == "done" else JobStatus.CANCELLED
                got_outcome = True
        return got_outcome

    def _poll(self) -> JobStatus:
        if self._status is JobStatus.RUNNING:
            if not self._drain() and self._proc is not None and not self._proc.is_alive():
                if not self._drain():  # data may have landed between the two checks
                    self._error = RuntimeError(f"job process exited with code {self._proc.exitcode}")
                    self._status = JobStatus.FAILED
        if self._status is not JobStatus.RUNNING:
            self._reap(block=False)
        return self._status

    def _reap(self, block: bool) -> None:
        """Join the finished process and close the queue; non-blocking unless `block`."""
        proc, q = self._proc, self._queue
        if proc is None:
            return
        if getattr(proc, "_popen", True) is None:  # never started: nothing to join
            self._proc = None
            self._queue = None
            if q is not None:
                q.close()
                q.cancel_join_thread()
            return
        proc.join(_EXIT_GRACE if block else 0)
        if proc.is_alive():
            if not block:
                return  # try again on the next poll
            proc.terminate()
            proc.join()
        self._drain()
        proc.close()
        if q is not None:
            q.close()
            q.join_thread()
        self._proc = None
        self._queue = None
        _ACTIVE.discard(self)

    # --- public ----------------------------------------------------------------------------

    @property
    def status(self) -> JobStatus:
        return self._poll()

    @property
    def progress(self) -> Progress | None:
        self._poll()
        return self._progress

    @property
    def progress_log(self) -> list[Progress]:
        """Every progress message received for the current job, in order; reset on submit."""
        self._poll()
        return self._progress_log

    @property
    def name(self) -> str | None:
        """Name of the current or last job."""
        return self._name

    def cancel(self) -> None:
        if self._poll() is JobStatus.RUNNING and self._cancel_event is not None:
            self._cancel_event.set()

    def shutdown(self, timeout: float = 10.0) -> None:
        """Ask a running job to cancel, wait up to `timeout`, then terminate it. No-op when idle."""
        if self._poll() is not JobStatus.RUNNING:
            return
        proc = self._proc
        self._cancel_event.set()
        proc.join(timeout)
        if proc.is_alive():
            proc.terminate()
            proc.join()
        self._poll()
        self._reap(block=True)

    def result(self) -> Any:
        """The job's return value after DONE (or CANCELLED); re-raises its error on FAILED."""
        status = self._poll()
        if status is JobStatus.FAILED:
            raise self._error  # type: ignore[misc]
        if status is JobStatus.RUNNING:
            raise RuntimeError("job is still running")
        if status is JobStatus.IDLE:
            raise RuntimeError("no job has been submitted")
        return self._value

    def wait(self, timeout: float | None = None) -> JobStatus:
        deadline = None if timeout is None else time.monotonic() + timeout
        while self._poll() is JobStatus.RUNNING:
            if deadline is not None and time.monotonic() >= deadline:
                break
            time.sleep(0.02)
        if self._status is not JobStatus.RUNNING:
            self._reap(block=True)
        return self._status


# atexit runs hooks last-registered-first. multiprocessing.util registers its own exit hook (which joins
# non-daemon children) when it is imported, so it is imported above, BEFORE this registration: our hook then
# runs first and cancels/terminates the job instead of waiting for it to finish.
# multiprocessing.util.get_logger() also unregisters and re-registers that hook (so that it runs last); calling
# it here is defensive, so that re-registration cannot land after ours.
multiprocessing.util.get_logger()
@atexit.register
def _shutdown_all() -> None:
    for runner in list(_ACTIVE):
        try:
            runner.shutdown()
        except Exception:  # noqa: BLE001
            pass
