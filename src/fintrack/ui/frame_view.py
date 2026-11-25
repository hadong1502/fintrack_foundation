"""Frame view: shows one grayscale frame with zoom/pan and an overlay scene (ticket #3). STUB."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView


class FrameView(QGraphicsView):
    overlay_scene: QGraphicsScene
    frame_item: QGraphicsPixmapItem

    def __init__(self, parent=None):
        raise NotImplementedError

    def set_frame(self, frame: np.ndarray | None) -> None:
        raise NotImplementedError

    def show_message(self, text: str) -> None:
        raise NotImplementedError

    def fit(self) -> None:
        raise NotImplementedError
