"""KinematicsTab shell: files left, sketch middle, table right, plot and Export along the bottom."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSplitter, QVBoxLayout, QWidget

from fintrack.ui.kinematics.files_panel import PoseFilesPanel
from fintrack.ui.kinematics.preview import PreviewEvaluator
from fintrack.ui.kinematics.sketch import FishSketch
from fintrack.ui.kinematics.trace_plot import TracePlot
from fintrack.ui.kinematics.variable_table import VariableTable

if TYPE_CHECKING:
    from fintrack.core import Project


class KinematicsTab(QWidget):
    """Empty regions that later tickets fill: files (#19), sketch (#22), table (#20), plot (#21), export (#24)."""

    def __init__(self, project: Project, parent: QWidget | None = None):
        super().__init__(parent)
        self.project = project
        self.files_panel = PoseFilesPanel(project)
        self.sketch = FishSketch()
        self.table = VariableTable(project)
        self.plot = TracePlot()
        self.preview = PreviewEvaluator(self)
        self.preview_message = QLabel()
        self.preview_message.setWordWrap(True)
        self.export_button = QPushButton("Export")

        top = QSplitter(Qt.Horizontal)
        top.addWidget(self.files_panel)
        top.addWidget(self.sketch)
        top.addWidget(self.table)
        top.setSizes([250, 400, 450])

        plot_column = QVBoxLayout()
        plot_column.setContentsMargins(0, 0, 0, 0)
        plot_column.addWidget(self.plot, 1)
        plot_column.addWidget(self.preview_message, 0)
        bottom = QHBoxLayout()
        bottom.addLayout(plot_column, 1)
        bottom.addWidget(self.export_button, 0, Qt.AlignBottom)
        bottom_widget = QWidget()
        bottom_widget.setLayout(bottom)

        outer = QSplitter(Qt.Vertical)
        outer.addWidget(top)
        outer.addWidget(bottom_widget)
        outer.setSizes([450, 300])
        layout = QVBoxLayout(self)
        layout.addWidget(outer)

        self.table.variableSetChanged.connect(self._request_preview)
        self.files_panel.entriesChanged.connect(self._request_preview)
        self.table.selectionChanged.connect(self._show_preview)
        self.preview.evaluated.connect(self._on_evaluated)
        self._request_preview()
        self._wire_sketch()

    def _wire_sketch(self) -> None:
        self.table.variableSetChanged.connect(self._sketch_variable_set)
        self.table.selectionChanged.connect(self.sketch.set_selected)
        self.files_panel.entriesChanged.connect(self._sketch_entries)
        self.plot.cursorMoved.connect(self.sketch.set_cursor_frame)
        self._sketch_variable_set()
        self.sketch.set_selected(self.table.selected_name())
        self._sketch_entries()

    def _sketch_variable_set(self, *_args) -> None:
        self.sketch.set_variable_set(self.table.variable_set())

    def _sketch_entries(self) -> None:
        self.sketch.set_entries(self.files_panel.entries())

    def _request_preview(self, *_args) -> None:
        self.preview.request(self.table.variable_set(), self.files_panel.entries())

    def _show_preview(self, *_args) -> None:
        self.plot.show_variable(self.preview.results(), self.table.selected_name())

    def _on_evaluated(self, _results) -> None:
        self._show_preview()
        labels = {e.path: e.video_id or Path(e.path).stem for e in self.files_panel.entries()}
        self.preview_message.setText(
            "\n".join(
                f"Couldn't read {labels.get(path, Path(path).stem)}: {message}"
                for path, message in self.preview.errors().items()
            )
        )
