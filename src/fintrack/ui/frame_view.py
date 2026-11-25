"""Frame view: shows one grayscale frame with zoom/pan and an overlay scene (ticket #3)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QImage, QKeyEvent, QPainter, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
)

_ZOOM_STEP = 1.25
_NAV_KEYS = {
    Qt.Key_Left,
    Qt.Key_Right,
    Qt.Key_Up,
    Qt.Key_Down,
    Qt.Key_Space,
    Qt.Key_Home,
    Qt.Key_End,
}


class FrameView(QGraphicsView):
    """Grayscale frame display. Overlays go in `overlay_scene` (== `scene()`), in frame pixel coords."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.overlay_scene = QGraphicsScene(self)
        self.setScene(self.overlay_scene)
        self.frame_item = QGraphicsPixmapItem()
        self.overlay_scene.addItem(self.frame_item)
        self._message_item: QGraphicsSimpleTextItem | None = None
        self._user_zoomed = False
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setRenderHint(QPainter.SmoothPixmapTransform, False)

    def _clear_message(self) -> None:
        if self._message_item is not None:
            self.overlay_scene.removeItem(self._message_item)
            self._message_item = None

    def set_frame(self, frame: np.ndarray | None) -> None:
        self._clear_message()
        if frame is None:
            self.frame_item.setPixmap(QPixmap())
            return
        h, w = frame.shape
        frame = np.ascontiguousarray(frame)
        image = QImage(frame.data, w, h, w, QImage.Format_Grayscale8).copy()
        old_size = self.frame_item.pixmap().size()
        self.frame_item.setPixmap(QPixmap.fromImage(image))
        self.overlay_scene.setSceneRect(self.frame_item.boundingRect())
        if old_size != self.frame_item.pixmap().size() or not self._user_zoomed:
            self.fit()

    def show_message(self, text: str) -> None:
        self.frame_item.setPixmap(QPixmap())
        self._clear_message()
        item = QGraphicsSimpleTextItem(text)
        item.setBrush(self.palette().text())
        self.overlay_scene.addItem(item)
        self._message_item = item
        rect = item.boundingRect()
        item.setPos(-rect.width() / 2, -rect.height() / 2)
        self.overlay_scene.setSceneRect(item.sceneBoundingRect())
        self.resetTransform()
        self.centerOn(QPointF(0, 0))
        self._user_zoomed = False

    def fit(self) -> None:
        self._user_zoomed = False
        if self.frame_item.boundingRect().isEmpty():
            return
        self.fitInView(self.frame_item, Qt.KeepAspectRatio)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if not self._user_zoomed:
            self.fit()

    def wheelEvent(self, event: QWheelEvent) -> None:
        dy = event.angleDelta().y()
        if dy == 0:
            event.ignore()
            return
        factor = _ZOOM_STEP if dy > 0 else 1 / _ZOOM_STEP
        self._user_zoomed = True
        self.scale(factor, factor)
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        # Do not scroll on arrows/space: let the parent (player) handle them.
        if event.key() in _NAV_KEYS:
            event.ignore()
            return
        super().keyPressEvent(event)
