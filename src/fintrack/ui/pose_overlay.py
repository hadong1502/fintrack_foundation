"""Pose overlay drawn on the player's overlay scene (ticket #6)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QPen
from PySide6.QtWidgets import QGraphicsEllipseItem, QGraphicsItem, QGraphicsLineItem, QGraphicsScene

from fintrack.core import KEYPOINT_COLORS, KEYPOINTS, SKELETON, Pose

DOT_RADIUS = 3.0


class PoseOverlay:
    """Keypoint dots and skeleton lines in frame pixel coordinates (xy - origin). One pose at a time."""

    def __init__(self, scene: QGraphicsScene):
        self._scene = scene
        self.items: list[QGraphicsItem] = []

    def show(self, pose: Pose, origin: tuple[float, float] = (0.0, 0.0), flagged: np.ndarray | None = None) -> None:
        self.clear()
        visible = pose.visible
        points = {
            name: (float(pose.xy[i, 0]) - origin[0], float(pose.xy[i, 1]) - origin[1])
            for i, name in enumerate(KEYPOINTS)
            if visible[i]
        }
        flagged_names = {name for i, name in enumerate(KEYPOINTS) if flagged is not None and bool(flagged[i])}
        for a, b in SKELETON:
            if a in points and b in points:
                pen = QPen(QColor(255, 255, 255, 160))
                pen.setCosmetic(True)
                line = QGraphicsLineItem(*points[a], *points[b])
                line.setPen(pen)
                line.setZValue(10)
                self._add(line)
        for name, (x, y) in points.items():
            dot = QGraphicsEllipseItem(-DOT_RADIUS, -DOT_RADIUS, 2 * DOT_RADIUS, 2 * DOT_RADIUS)
            dot.setPos(x, y)
            dot.setBrush(QBrush(QColor(*KEYPOINT_COLORS[name])))
            if name in flagged_names:
                outline = QPen(QColor(255, 255, 255))
                outline.setWidth(2)
                outline.setStyle(Qt.PenStyle.DashLine)
                outline.setCosmetic(True)
                dot.setPen(outline)
            else:
                dot.setPen(QPen(Qt.PenStyle.NoPen))
            dot.setData(Qt.ItemDataRole.UserRole, name)
            dot.setData(Qt.ItemDataRole.UserRole + 1, name in flagged_names)
            dot.setZValue(11)
            self._add(dot)

    def _add(self, item: QGraphicsItem) -> None:
        self._scene.addItem(item)
        self.items.append(item)

    def clear(self) -> None:
        for item in self.items:
            if item.scene() is self._scene:
                self._scene.removeItem(item)
        self.items = []

    @property
    def visible(self) -> bool:
        return bool(self.items)
