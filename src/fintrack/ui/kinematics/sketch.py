"""The fish sketch with live highlighting (spec #16, ticket #22). Interface stubs: the implementation follows."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PySide6.QtWidgets import QComboBox, QSpinBox, QWidget

from fintrack.core.kinematics import PoseFileEntry, VariableSet


@dataclass(frozen=True)
class DrawnItem:
    kind: str  # "point" | "vector" | "angle" | "projection" | "axis"
    xy: np.ndarray  # (k, 2) original pose-pixel coordinates at the shown frame
    label: str
    sign: int = 0  # angle items: +1 / -1 / 0; 0 for every other kind
    dashed: bool = False  # True for projection items
    right_angle_mark: bool = False  # True for projection items


class FishSketch(QWidget):
    member_spin: QSpinBox
    pose_box: QComboBox

    def __init__(self, parent: QWidget | None = None):
        raise NotImplementedError

    def set_variable_set(self, variable_set: VariableSet) -> None:
        raise NotImplementedError

    def set_selected(self, name: str | None) -> None:
        raise NotImplementedError

    def set_entries(self, entries: Sequence[PoseFileEntry]) -> None:
        raise NotImplementedError

    def set_cursor_frame(self, frame: int) -> None:
        raise NotImplementedError

    def drawn_items(self) -> list[DrawnItem]:
        raise NotImplementedError

    def pose_xy(self) -> np.ndarray:
        raise NotImplementedError

    def shown_frame(self) -> int | None:
        raise NotImplementedError

    def to_screen(self, xy: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def value_text(self) -> str:
        raise NotImplementedError
