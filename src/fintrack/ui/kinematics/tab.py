"""KinematicsTab shell: files left, sketch middle, table right, plot and Export along the bottom."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSplitter, QVBoxLayout, QWidget

from fintrack.core.kinematics import KinematicsError, check_variable_set, evaluate, export_kinematics, read_pose_file
from fintrack.ui.kinematics.files_panel import PoseFilesPanel
from fintrack.ui.kinematics.preview import PreviewEvaluator
from fintrack.ui.kinematics.sketch import FishSketch
from fintrack.ui.kinematics.trace_plot import TracePlot
from fintrack.ui.kinematics.variable_table import VariableTable

if TYPE_CHECKING:
    from fintrack.core import Project


def _ask_export_folder(suggested: str) -> str | None:
    return QFileDialog.getExistingDirectory(None, "Export kinematics to", suggested) or None


def _scrolled(widget: QWidget, min_width: int = 160, min_height: int = 120) -> QScrollArea:
    """The widget in a scroll area that follows its width (so wrapping content re-flows) and only scrolls once the
    region is below a minimum size."""
    widget.setMinimumSize(max(widget.minimumSize().width(), min_width), max(widget.minimumSize().height(), min_height))
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.NoFrame)
    area.setWidget(widget)
    return area


class KinematicsTab(QWidget):
    """Empty regions that later tickets fill: files (#19), sketch (#22), table (#20), plot (#21), export (#24)."""

    def __init__(self, project: Project, parent: QWidget | None = None):
        super().__init__(parent)
        self.project = project
        # Read before the panels save anything: a corrupt section is replaced by the defaults on the first save.
        self.state_message = QLabel(project.kinematics_state_error() or "")
        self.state_message.setVisible(bool(self.state_message.text()))
        self.files_panel = PoseFilesPanel(project)
        self.sketch = FishSketch()
        self.table = VariableTable(project)
        self.plot = TracePlot()
        self.preview = PreviewEvaluator(self)
        self.preview_message = QLabel()
        self.preview_message.setWordWrap(True)
        self.export_button = QPushButton("Export")
        self.export_message = QLabel()
        self.export_message.setWordWrap(True)
        self.export_message.setMaximumWidth(220)
        self.choose_export_folder: Callable[[str], str | None] = _ask_export_folder

        top = QSplitter(Qt.Horizontal)
        top.addWidget(_scrolled(self.files_panel))
        top.addWidget(_scrolled(self.sketch))
        top.addWidget(_scrolled(self.table))
        top.setSizes([250, 400, 450])

        plot_column = QVBoxLayout()
        plot_column.setContentsMargins(0, 0, 0, 0)
        plot_column.addWidget(self.plot, 1)
        plot_column.addWidget(self.preview_message, 0)
        bottom = QHBoxLayout()
        bottom.addLayout(plot_column, 1)
        export_column = QVBoxLayout()
        export_column.addStretch(1)
        export_column.addWidget(self.export_message)
        export_column.addWidget(self.export_button)
        bottom.addLayout(export_column, 0)
        bottom_widget = QWidget()
        bottom_widget.setLayout(bottom)
        bottom_widget.setMinimumWidth(300)  # the plot region is not scrolled: the plot shrinks with it

        outer = QSplitter(Qt.Vertical)
        outer.addWidget(top)
        outer.addWidget(bottom_widget)
        outer.setSizes([450, 300])
        layout = QVBoxLayout(self)
        layout.addWidget(self.state_message)
        layout.addWidget(outer)

        self.table.variableSetChanged.connect(self._request_preview)
        self.files_panel.entriesChanged.connect(self._request_preview)
        self.table.selectionChanged.connect(self._show_preview)
        self.preview.evaluated.connect(self._on_evaluated)
        self.export_button.clicked.connect(lambda *_: self.export())
        self._request_preview()
        self._wire_sketch()

    def flush(self) -> None:
        """Save edits still waiting in the table's delay."""
        self.table.flush()

    def closeEvent(self, event) -> None:  # noqa: N802
        self.flush()
        super().closeEvent(event)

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

    def export(self) -> list[Path]:
        """Evaluate every ticked file afresh and write the export; [] when refused, cancelled or failed."""
        variable_set = self.table.variable_set()
        for k, row in enumerate(check_variable_set(variable_set), start=1):
            if not row.ok:
                self.export_message.setText(f"Can't export: row {k}: {row.message}")
                return []
        ticked = [e for e in self.files_panel.entries() if e.ticked]
        if not ticked:
            self.export_message.setText("Tick at least one pose file to export.")
            return []
        for entry in ticked:
            if entry.fps is None:
                self.export_message.setText(f"Can't export: {Path(entry.path).name} has no frame rate.")
                return []
        folder = self.choose_export_folder(str(Path(ticked[0].path).parent))
        if not folder:
            return []
        items = []
        try:
            for entry in ticked:
                try:
                    track = read_pose_file(entry.path, entry.likelihood_cutoff)
                except Exception as error:  # noqa: BLE001  # a garbage file can raise any library error
                    raise KinematicsError(f"Can't export: couldn't read {Path(entry.path).name}: {error}") from error
                try:
                    ev = evaluate(variable_set, track, entry.fps, entry.window, geometry_frames=())
                except Exception as error:  # noqa: BLE001  # never escape the Qt slot
                    raise KinematicsError(
                        f"Can't export: couldn't evaluate {Path(entry.path).name}: {error}"
                    ) from error
                items.append((entry, ev))
            paths = export_kinematics(items, variable_set, folder)
        except KinematicsError as error:
            self.export_message.setText(str(error))
            return []
        except Exception as error:  # noqa: BLE001  # anything else is shown too; nothing escapes the Qt slot
            self.export_message.setText(f"Export failed: {error}")
            return []
        self.export_message.setText(f"Exported {len(paths)} files to {folder}.")
        return paths

    def _request_preview(self, *_args) -> None:
        self.preview.request(self.table.variable_set(), self.files_panel.entries())

    def _show_preview(self, *_args) -> None:
        self.plot.show_variable(self.preview.results(), self.table.selected_name())

    def _on_evaluated(self, results) -> None:
        self._show_preview()
        labels = {e.path: e.video_id or Path(e.path).stem for e in self.files_panel.entries()}

        def label(path) -> str:
            return labels.get(path, Path(path).stem)

        lines = [f"Couldn't read {label(path)}: {message}" for path, message in self.preview.errors().items()]
        lines += [
            f"Couldn't evaluate {label(path)}: {message}"
            for path, message in self.preview.evaluation_errors().items()
        ]
        lines += [
            f"{label(entry.path)}: {ev.frames_with_missing_keypoints} frames have missing keypoints; values that "
            "use them are empty there (not interpolated)."
            for entry, ev in results
            if ev.frames_with_missing_keypoints
        ]
        self.preview_message.setText("\n".join(lines))
