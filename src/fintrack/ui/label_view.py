"""Label view: a frame view where keypoints are placed, moved and drawn (ticket #10).

Coordinate convention (DeepLabCut pixel centres): an original-pixel label (x, y) is the CENTRE of pixel (x, y), so it
is drawn at scene position (x + 0.5 - ox, y + 0.5 - oy), where (ox, oy) is the display origin (the crop offset for
the adjusted view, (0, 0) for the original view). `to_original` is the exact inverse: mapToScene(pos) - 0.5 + origin.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPoint, QPointF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QMouseEvent, QPen
from PySide6.QtWidgets import QGraphicsEllipseItem, QGraphicsItem, QGraphicsLineItem, QGraphicsView

from fintrack.core import KEYPOINT_COLORS, KEYPOINTS, SKELETON, Pose
from fintrack.ui.frame_view import _ZOOM_STEP, FrameView

DOT_RADIUS = 4.0  # screen pixels (cosmetic)
HIT_RADIUS = 6.0  # screen pixels: a click this close to a dot grabs it instead of placing a point


class LabelView(FrameView):
    pointPlaced = Signal(str, float, float)  # keypoint, x, y in ORIGINAL pixels
    pointMoved = Signal(str, float, float)
    pointSelected = Signal(str)  # a click or drag grabbed this keypoint

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDragMode(QGraphicsView.NoDrag)
        self.setFocusPolicy(Qt.StrongFocus)
        self._origin = (0.0, 0.0)
        self._selected: str | None = None
        self._points: dict[str, QPointF] = {}  # visible keypoint -> scene position
        self._items: list[QGraphicsItem] = []
        self.original_size: tuple[int, int] | None = None  # (w, h) of the original frame; drags clamp to it
        self._grabbed: str | None = None
        self._pan_last: QPoint | None = None

    # -- drawing ---------------------------------------------------------------------------------------------
    def set_pose(self, pose: Pose, origin: tuple[float, float], selected: str | None) -> None:
        for item in self._items:
            if item.scene() is self.overlay_scene:
                self.overlay_scene.removeItem(item)
        self._items = []
        self._origin = (float(origin[0]), float(origin[1]))
        self._selected = selected
        visible = pose.visible
        self._points = {
            name: QPointF(float(pose.xy[i, 0]) + 0.5 - self._origin[0], float(pose.xy[i, 1]) + 0.5 - self._origin[1])
            for i, name in enumerate(KEYPOINTS)
            if visible[i]
        }
        for a, b in SKELETON:
            if a in self._points and b in self._points:
                pen = QPen(QColor(255, 255, 255, 153))
                pen.setCosmetic(True)
                line = QGraphicsLineItem(self._points[a].x(), self._points[a].y(), self._points[b].x(), self._points[b].y())
                line.setPen(pen)
                line.setZValue(10)
                self._add(line)
        for name, pos in self._points.items():
            dot = QGraphicsEllipseItem(-DOT_RADIUS, -DOT_RADIUS, 2 * DOT_RADIUS, 2 * DOT_RADIUS)
            dot.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
            dot.setPos(pos)
            dot.setBrush(QBrush(QColor(*KEYPOINT_COLORS[name])))
            if name == selected:
                ring = QPen(QColor(255, 255, 255))
                ring.setWidth(2)
                ring.setCosmetic(True)
                dot.setPen(ring)
            else:
                dot.setPen(QPen(Qt.PenStyle.NoPen))
            dot.setData(Qt.ItemDataRole.UserRole, name)
            dot.setZValue(11)
            self._add(dot)

    def _add(self, item: QGraphicsItem) -> None:
        self.overlay_scene.addItem(item)
        self._items.append(item)

    def to_original(self, view_pos: QPoint) -> tuple[float, float]:
        scene = self.mapToScene(view_pos)
        return scene.x() - 0.5 + self._origin[0], scene.y() - 0.5 + self._origin[1]

    def _clamp(self, x: float, y: float) -> tuple[float, float]:
        """Clamp original-pixel coords to the original frame (pixel-centre coords: [0, w-1] x [0, h-1])."""
        if self.original_size is not None:
            w, h = self.original_size
        else:
            pm = self.frame_item.pixmap()
            w, h = pm.width() + self._origin[0], pm.height() + self._origin[1]
        return min(max(x, 0.0), w - 1.0), min(max(y, 0.0), h - 1.0)

    def _point_at(self, view_pos: QPoint) -> str | None:
        best, best_d = None, HIT_RADIUS
        for name, pos in self._points.items():
            p = self.mapFromScene(pos)
            d = math.hypot(p.x() - view_pos.x(), p.y() - view_pos.y())
            if d <= best_d:
                best, best_d = name, d
        return best

    # -- zoom ------------------------------------------------------------------------------------------------
    def zoom(self, steps: int) -> None:
        self._user_zoomed = True
        factor = _ZOOM_STEP**steps
        self.scale(factor, factor)

    # -- keys: Tab / Shift+Tab are ours, not focus navigation ------------------------------------------------
    def focusNextPrevChild(self, next: bool) -> bool:  # noqa: A002
        return False

    # -- mouse -----------------------------------------------------------------------------------------------
    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position().toPoint()
        if event.button() == Qt.LeftButton:
            if self.frame_item.pixmap().isNull():
                return
            name = self._point_at(pos)
            if name is not None:
                self._grabbed = name
                self.pointSelected.emit(name)
            elif self._selected is not None and self.frame_item.boundingRect().contains(self.mapToScene(pos)):
                x, y = self._clamp(*self.to_original(pos))
                self.pointPlaced.emit(self._selected, x, y)
            event.accept()
        elif event.button() in (Qt.RightButton, Qt.MiddleButton):
            self._pan_last = pos
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position().toPoint()
        if self._grabbed is not None:
            x, y = self._clamp(*self.to_original(pos))
            self.pointMoved.emit(self._grabbed, x, y)
            event.accept()
        elif self._pan_last is not None:
            delta = pos - self._pan_last
            self._pan_last = pos
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            self._user_zoomed = True
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton and self._grabbed is not None:
            self._grabbed = None
            event.accept()
        elif event.button() in (Qt.RightButton, Qt.MiddleButton) and self._pan_last is not None:
            self._pan_last = None
            self.unsetCursor()
            event.accept()
        else:
            super().mouseReleaseEvent(event)
