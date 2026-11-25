"""Background jobs: one long job (annotation run or fine-tune) at a time, in a separate process."""

from __future__ import annotations

from enum import Enum
from typing import Any, Callable

from fintrack.core.types import Progress


class JobStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobRunner:
    """One background job at a time. Runs `fn(progress, cancel)` in a separate process."""

    def __init__(self):
        raise NotImplementedError("implemented by ticket #12")

    def submit(self, name: str, fn: Callable[..., Any], *args, **kwargs) -> None:
        """JobBusyError if a job is running."""
        raise NotImplementedError("implemented by ticket #12")

    @property
    def status(self) -> JobStatus:
        raise NotImplementedError("implemented by ticket #12")

    @property
    def progress(self) -> Progress | None:
        raise NotImplementedError("implemented by ticket #12")

    @property
    def name(self) -> str | None:
        """Name of the current or last job."""
        raise NotImplementedError("implemented by ticket #12")

    def cancel(self) -> None:
        raise NotImplementedError("implemented by ticket #12")

    def result(self) -> Any:
        """The job's return value after DONE; re-raises its error on FAILED."""
        raise NotImplementedError("implemented by ticket #12")

    def wait(self, timeout: float | None = None) -> JobStatus:
        raise NotImplementedError("implemented by ticket #12")
