"""Background evaluation for the Kinematics trace preview (spec #16, ticket #21)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from fintrack.core.kinematics import Evaluation, PoseFileEntry, VariableSet, evaluate, read_pose_file  # noqa: F401

PREVIEW_DELAY_MS = 300


class PreviewEvaluator(QObject):
    evaluated = Signal(object)  # list[tuple[PoseFileEntry, Evaluation]], on the GUI thread

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        raise NotImplementedError

    def request(self, variable_set: VariableSet, entries: Sequence[PoseFileEntry]) -> None:
        raise NotImplementedError

    def results(self) -> list[tuple[PoseFileEntry, Evaluation]]:
        raise NotImplementedError

    def errors(self) -> dict[Path, str]:
        raise NotImplementedError

    def busy(self) -> bool:
        raise NotImplementedError

    def shutdown(self) -> None:
        raise NotImplementedError
