"""KinematicsTab shell: files left, sketch middle, table right, plot and Export along the bottom."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QSplitter, QVBoxLayout, QWidget

from fintrack.ui.kinematics.files_panel import PoseFilesPanel
from fintrack.ui.kinematics.variable_table import VariableTable

if TYPE_CHECKING:
    from fintrack.core import Project


class KinematicsTab(QWidget):
    """Empty regions that later tickets fill: files (#19), sketch (#22), table (#20), plot (#21), export (#24)."""

    def __init__(self, project: Project, parent: QWidget | None = None):
        super().__init__(parent)
        self.project = project
        self.files_panel = PoseFilesPanel(project)
        self.sketch = QWidget()
        self.table = VariableTable(project)
        self.plot = pg.PlotWidget()
        self.export_button = QPushButton("Export")

        top = QSplitter(Qt.Horizontal)
        top.addWidget(self.files_panel)
        top.addWidget(self.sketch)
        top.addWidget(self.table)
        top.setSizes([250, 400, 450])

        bottom = QHBoxLayout()
        bottom.addWidget(self.plot, 1)
        bottom.addWidget(self.export_button, 0, Qt.AlignBottom)
        bottom_widget = QWidget()
        bottom_widget.setLayout(bottom)

        outer = QSplitter(Qt.Vertical)
        outer.addWidget(top)
        outer.addWidget(bottom_widget)
        outer.setSizes([450, 300])
        layout = QVBoxLayout(self)
        layout.addWidget(outer)
