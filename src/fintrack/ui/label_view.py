"""Label view: a frame view where keypoints are placed, moved and drawn (ticket #10)."""

from __future__ import annotations

from PySide6.QtCore import QPoint, Signal

from fintrack.core import Pose
from fintrack.ui.frame_view import FrameView


class LabelView(FrameView):
    pointPlaced = Signal(str, float, float)  # keypoint, x, y in ORIGINAL pixels
    pointMoved = Signal(str, float, float)

    def __init__(self, parent=None):
        raise NotImplementedError

    def set_pose(self, pose: Pose, origin: tuple[float, float], selected: str | None) -> None:
        raise NotImplementedError

    def to_original(self, view_pos: QPoint) -> tuple[float, float]:
        raise NotImplementedError
