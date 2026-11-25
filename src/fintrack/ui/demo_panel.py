"""Demo panel on the Annotate tab: model picker and Demo run button (ticket #6 stub)."""

from __future__ import annotations

from typing import Callable

from PySide6.QtWidgets import QComboBox, QLabel, QPushButton, QWidget

from fintrack.core import DeviceInfo, FilterSettings, ModelInfo, ModelLibrary, Predictor
from fintrack.ui.pose_overlay import PoseOverlay


class DemoPanel(QWidget):
    model_box: QComboBox
    demo_button: QPushButton
    status_label: QLabel
    overlay: PoseOverlay
    tail_chain: bool = True
    filters: FilterSettings | None = None

    def __init__(
        self,
        workspace,
        library: ModelLibrary | None,
        device: DeviceInfo | None = None,
        predictor_factory: Callable[[ModelInfo, str | None], Predictor] = Predictor,
        parent=None,
    ):
        raise NotImplementedError

    def refresh_models(self) -> None:
        raise NotImplementedError

    def run_demo(self) -> None:
        raise NotImplementedError

    def clear(self) -> None:
        raise NotImplementedError
