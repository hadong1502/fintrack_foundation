"""Pose overlay drawn on the player's overlay scene (ticket #6 stub)."""

from __future__ import annotations

from PySide6.QtWidgets import QGraphicsItem, QGraphicsScene

from fintrack.core import Pose


class PoseOverlay:
    items: list[QGraphicsItem]

    def __init__(self, scene: QGraphicsScene):
        raise NotImplementedError

    def show(self, pose: Pose, origin: tuple[float, float] = (0.0, 0.0)) -> None:
        raise NotImplementedError

    def clear(self) -> None:
        raise NotImplementedError

    @property
    def visible(self) -> bool:
        raise NotImplementedError
