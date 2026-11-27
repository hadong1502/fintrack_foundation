"""The trace plot of the Kinematics tab (spec #16). Stub: behaviour is implemented in ticket #21 task 4."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QVBoxLayout, QWidget

from fintrack.core.kinematics import PoseFileEntry
from fintrack.core.kinematics.types import Evaluation


class TracePlot(QWidget):
    cursorMoved = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.plot_widget = pg.PlotWidget()
        self.cursor_line = pg.InfiniteLine(movable=True)
        self.plot_widget.addItem(self.cursor_line)
        self.unit_box = QComboBox()
        self.unit_box.addItems(["Frames", "ms"])
        layout = QVBoxLayout(self)
        layout.addWidget(self.unit_box)
        layout.addWidget(self.plot_widget)

    def show_variable(self, items: Sequence[tuple[PoseFileEntry, Evaluation]], name: str | None) -> None:
        raise NotImplementedError

    def set_x_unit(self, unit: str) -> None:
        raise NotImplementedError

    def x_unit(self) -> str:
        raise NotImplementedError

    def curve_labels(self) -> list[str]:
        raise NotImplementedError

    def curve_data(self, label: str) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def curve_color(self, label: str) -> str:
        raise NotImplementedError

    def curve_style(self, label: str) -> str:
        raise NotImplementedError

    def window_regions(self) -> list[tuple[str, float, float]]:
        raise NotImplementedError

    def summary_text(self) -> str:
        raise NotImplementedError

    def message_text(self) -> str:
        raise NotImplementedError

    def set_cursor_frame(self, frame: int) -> None:
        raise NotImplementedError

    def cursor_frame(self) -> int | None:
        raise NotImplementedError
