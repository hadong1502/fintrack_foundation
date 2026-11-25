"""Video player widget (ticket #3)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from fintrack.core import VideoSource
from fintrack.ui.frame_view import FrameView


class PlayerWidget(QWidget):
    frameChanged = Signal(int)

    view: FrameView

    def __init__(self, parent=None):
        super().__init__(parent)
        self._source: VideoSource | None = None
        self._transform: Callable[[np.ndarray, int], np.ndarray] | None = None
        self._index = 0
        self._fps = 30.0

        self.view = FrameView(self)
        self.play_button = QPushButton("Play")
        self.play_button.setObjectName("play_button")
        self.scrub_slider = QSlider(Qt.Horizontal)
        self.scrub_slider.setObjectName("scrub_slider")
        self.frame_box = QSpinBox()
        self.frame_box.setObjectName("frame_box")
        self.speed_box = QDoubleSpinBox()
        self.speed_box.setObjectName("speed_box")
        self.speed_box.setRange(1.0, 1000.0)
        self.speed_box.setDecimals(1)
        self.speed_box.setSuffix(" fps")
        self.speed_box.setValue(self._fps)
        self.time_label = QLabel("")
        self.time_label.setObjectName("time_label")

        controls = QHBoxLayout()
        for w in (self.play_button, self.scrub_slider, self.frame_box, self.speed_box, self.time_label):
            controls.addWidget(w)
        controls.setStretchFactor(self.scrub_slider, 1)
        layout = QVBoxLayout(self)
        layout.addWidget(self.view, 1)
        layout.addLayout(controls)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._set_timer_interval()

        self.play_button.clicked.connect(self.toggle_play)
        self.scrub_slider.valueChanged.connect(self.seek)
        self.frame_box.valueChanged.connect(self.seek)
        self.speed_box.valueChanged.connect(self.set_playback_fps)
        self.setFocusPolicy(Qt.StrongFocus)
        self.set_video(None)

    # --- video / rendering -------------------------------------------------
    def set_video(self, source: VideoSource | None) -> None:
        self._timer.stop()
        self._source = source
        self._index = 0
        has = source is not None
        for w in (self.play_button, self.scrub_slider, self.frame_box, self.speed_box):
            w.setEnabled(has)
        last = max(source.n_frames - 1, 0) if source is not None else 0
        for w in (self.scrub_slider, self.frame_box):
            with QSignalBlocker(w):
                w.setRange(0, last)
        self._update_labels()
        self.refresh()
        self.frameChanged.emit(0)

    def set_frame_transform(self, fn: Callable[[np.ndarray, int], np.ndarray] | None) -> None:
        self._transform = fn
        self.refresh()

    def refresh(self) -> None:
        if self._source is None:
            self.view.set_frame(None)
            return
        frame = self._source.frame(self._index)
        if self._transform is not None:
            frame = self._transform(frame, self._index)
        self.view.set_frame(frame)

    def _update_labels(self) -> None:
        for w in (self.scrub_slider, self.frame_box):
            with QSignalBlocker(w):
                w.setValue(self._index)
        t = self.time_ms
        self.time_label.setText("fps unknown" if t is None else f"{t:.1f} ms")
        self.play_button.setText("Pause" if self.playing else "Play")

    # --- navigation --------------------------------------------------------
    def seek(self, index: int) -> None:
        if self._source is None:
            return
        index = max(0, min(int(index), self._source.n_frames - 1))
        if index == self._index:
            self._update_labels()
            return
        self._index = index
        self._update_labels()
        self.refresh()
        self.frameChanged.emit(index)

    def step(self, delta: int) -> None:
        self.seek(self._index + delta)

    def _tick(self) -> None:
        self.step(1)
        if self._source is None or self._index >= self._source.n_frames - 1:
            self.pause()

    def play(self) -> None:
        if self._source is None or self._index >= self._source.n_frames - 1:
            return
        self._timer.start()
        self._update_labels()

    def pause(self) -> None:
        self._timer.stop()
        self._update_labels()

    def toggle_play(self) -> None:
        if self.playing:
            self.pause()
        else:
            self.play()

    def _set_timer_interval(self) -> None:
        self._timer.setInterval(max(1, round(1000 / self._fps)))

    def set_playback_fps(self, fps: float) -> None:
        self._fps = float(min(1000.0, max(1.0, fps)))
        self._set_timer_interval()
        with QSignalBlocker(self.speed_box):
            self.speed_box.setValue(self._fps)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        amount = 10 if event.modifiers() & Qt.ShiftModifier else 1
        if key == Qt.Key_Left:
            self.step(-amount)
        elif key == Qt.Key_Right:
            self.step(amount)
        elif key == Qt.Key_Space:
            self.toggle_play()
        elif key == Qt.Key_Home:
            self.seek(0)
        elif key == Qt.Key_End and self._source is not None:
            self.seek(self._source.n_frames - 1)
        else:
            super().keyPressEvent(event)

    # --- properties --------------------------------------------------------
    @property
    def current_frame(self) -> int:
        return self._index

    @property
    def playing(self) -> bool:
        return self._timer.isActive()

    @property
    def playback_fps(self) -> float:
        return self._fps

    @property
    def time_ms(self) -> float | None:
        if self._source is None or not self._source.fps:
            return None
        return self._index / self._source.fps * 1000
