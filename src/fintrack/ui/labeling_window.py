"""Labeling window: place the 12 keypoints on chosen frames (ticket #10)."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtWidgets import QLabel, QListWidget, QPushButton, QWidget

from fintrack.core import Pose, Predictor, Project
from fintrack.ui.label_view import LabelView


class LabelingWindow(QWidget):
    view: LabelView
    keypoint_list: QListWidget
    eye_warning: QLabel
    swap_eyes_button: QPushButton
    status_label: QLabel
    index: int
    selected: str | None
    showing_original: bool

    def __init__(
        self,
        project: Project,
        items: Sequence[tuple[str, int]],
        predictor: Predictor | None = None,
        tail_chain: bool = True,
        parent=None,
        *,
        model_message: str | None = None,
    ):
        raise NotImplementedError

    def pose(self) -> Pose:
        raise NotImplementedError

    def go_to(self, index: int) -> None:
        raise NotImplementedError

    def save(self) -> None:
        raise NotImplementedError
