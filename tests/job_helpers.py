"""Picklable module-level job functions for JobRunner tests (spawned processes import this module)."""

from __future__ import annotations

import os
import time

from fintrack.core.types import Progress


def add(progress, cancel, a, b):
    return a + b


def pid(progress, cancel):
    return os.getpid()


def slow_count(progress, cancel, n, delay):
    """Sleep `delay` per step, report progress after each, stop early on cancel; return steps done."""
    done = 0
    for i in range(n):
        if cancel.cancelled:
            break
        time.sleep(delay)
        done = i + 1
        progress(Progress((i + 1) / n, f"step {i + 1}"))
    return done


def boom(progress, cancel):
    raise ValueError("boom")
