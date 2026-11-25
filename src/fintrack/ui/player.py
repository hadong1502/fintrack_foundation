"""Video player widget (ticket #3). STUB."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget

from fintrack.core import VideoSource
from fintrack.ui.frame_view import FrameView


class PlayerWidget(QWidget):
    frameChanged = Signal(int)

    view: FrameView

    def __init__(self, parent=None):
        raise NotImplementedError

    def set_video(self, source: VideoSource | None) -> None:
        raise NotImplementedError

    def set_frame_transform(self, fn: Callable[[np.ndarray, int], np.ndarray] | None) -> None:
        raise NotImplementedError

    def seek(self, index: int) -> None:
        raise NotImplementedError

    def step(self, delta: int) -> None:
        raise NotImplementedError

    def play(self) -> None:
        raise NotImplementedError

    def pause(self) -> None:
        raise NotImplementedError

    def toggle_play(self) -> None:
        raise NotImplementedError

    def set_playback_fps(self, fps: float) -> None:
        raise NotImplementedError

    def refresh(self) -> None:
        raise NotImplementedError

    @property
    def current_frame(self) -> int:
        raise NotImplementedError

    @property
    def playing(self) -> bool:
        raise NotImplementedError

    @property
    def playback_fps(self) -> float:
        raise NotImplementedError

    @property
    def time_ms(self) -> float | None:
        raise NotImplementedError
