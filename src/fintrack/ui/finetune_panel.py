"""Fine-tune panel on the Fine-tune tab: parent, training data, preset, name, Start/Cancel, loss curve (ticket #13 task 3)."""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget

from fintrack.core import DeviceInfo
from fintrack.core.finetune import run_fine_tune


class FineTunePanel(QWidget):
    """Plans and runs a fine-tune as a background job and shows its progress and outcome."""

    jobStarted = Signal()
    modelAdded = Signal(object)  # ModelInfo

    def __init__(self, workspace, library, runner, device: DeviceInfo | None = None, parent=None):
        super().__init__(parent)
        self.job_fn: Callable = run_fine_tune
        self.confirm: Callable[[str], bool] = lambda message: False
        raise NotImplementedError

    def refresh(self) -> None:
        raise NotImplementedError

    def start(self) -> None:
        raise NotImplementedError
