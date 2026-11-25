"""Run panel on the Annotate tab: output folder, options, Run/Cancel, progress and results (ticket #12)."""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget

from fintrack.core import DeviceInfo, ModelLibrary
from fintrack.core.annotate import run_annotation
from fintrack.core.jobs import JobRunner


class RunPanel(QWidget):
    jobFinished = Signal(object)  # list[VideoResult] or None

    def __init__(self, workspace, library: ModelLibrary, runner: JobRunner, device: DeviceInfo | None = None,
                 job_fn: Callable = run_annotation, choose_folder: Callable[[], str | None] | None = None,
                 confirm: Callable[[str], bool] | None = None, parent=None):
        super().__init__(parent)
        raise NotImplementedError("RunPanel is not implemented yet")
