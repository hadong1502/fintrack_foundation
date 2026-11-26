"""Fine-tune panel on the Fine-tune tab: parent, training data, preset, name, Start/Cancel, loss curve (ticket #13 task 3)."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Callable

from PySide6.QtCharts import QChart, QChartView, QLineSeries, QValueAxis
from PySide6.QtCore import QEvent, QObject, QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QVBoxLayout,
    QWidget,
)

from fintrack.core import DeviceInfo, ModelLibrary
from fintrack.core.errors import JobBusyError, ModelError
from fintrack.core.device import select_device
from fintrack.core.finetune import _TRAIN_END, _WRITE_END, FineTuneSettings, free_model_name, plan_fine_tune, run_fine_tune
from fintrack.core.settings import load_settings
from fintrack.core.finetune_data import default_full_set_dir, full_set_status
from fintrack.core.jobs import JobRunner, JobStatus

JOB_NAME = "Fine-tune"
_POLL_MS = 100
_MAX_NAME = 64  # the model name rule
_DATA = (
    ("New labels + replay set (recommended)", "replay"),
    ("New labels + full base training set", "full"),
    ("New labels only", "none"),
)
_PRESETS = (("Quick", "quick"), ("Standard", "standard"), ("Thorough", "thorough"))
WEIGHT_TIP = "Repeats each new label so new labels make up about a third of each epoch; each repeat is randomly transformed."
WEIGHT_OFF_TIP = (
    "Not available with \"New labels only\": new labels are all the training data, there is nothing to weigh them "
    "against."
)


def format_estimate(seconds: float) -> str:
    """'about N min' under an hour, else 'about H.H h'."""
    if seconds < 3600:
        return f"about {max(1, round(seconds / 60))} min"
    return f"about {seconds / 3600:.1f} h"


class FineTunePanel(QWidget):
    """Plans and runs a fine-tune as a background job and shows its progress and outcome."""

    jobStarted = Signal()
    modelAdded = Signal(object)  # ModelInfo

    def __init__(self, workspace, library: ModelLibrary, runner: JobRunner, device: DeviceInfo | None = None,
                 parent=None):
        super().__init__(parent)
        self.workspace = workspace
        self.library = library
        self.runner = runner
        self.device = device
        self.job_fn: Callable = run_fine_tune
        self.confirm: Callable[[str], bool] = self._ask_confirm
        self._active = False
        self._plan = None
        self._started: tuple[str, str, int] = ("", "", 0)  # (new name, parent name, held-out count)
        self._epochs = 1
        self._auto_name = ""
        self._full_reason = ""
        self._watched: set[int] = set()
        self._resolved: DeviceInfo | None = device

        self.parent_combo = QComboBox(self)
        self.data_combo = QComboBox(self)
        self.preset_combo = QComboBox(self)
        self.name_edit = QLineEdit(self)
        self.weight_checkbox = QCheckBox("Give new labels more weight", self)
        self.weight_checkbox.setToolTip(WEIGHT_TIP)
        self.summary_label = QLabel("", self)
        self.summary_label.setWordWrap(True)
        self.start_button = QPushButton("Start fine-tune", self)
        self.cancel_button = QPushButton("Cancel", self)
        self.cancel_button.setEnabled(False)
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.result_label = QLabel("", self)
        self.result_label.setWordWrap(True)

        for label, data in _DATA:
            self.data_combo.addItem(label, data)
        for label, data in _PRESETS:
            self.preset_combo.addItem(label, data)
        self.preset_combo.setCurrentIndex(1)

        self._series = QLineSeries()
        chart = QChart()
        chart.legend().hide()
        chart.addSeries(self._series)
        self._x_axis, self._y_axis = QValueAxis(), QValueAxis()
        self._x_axis.setTitleText("epoch")
        self._y_axis.setTitleText("loss")
        self._x_axis.setRange(0, 1)
        self._y_axis.setRange(0, 1)
        chart.addAxis(self._x_axis, Qt.AlignmentFlag.AlignBottom)
        chart.addAxis(self._y_axis, Qt.AlignmentFlag.AlignLeft)
        self._series.attachAxis(self._x_axis)
        self._series.attachAxis(self._y_axis)
        self.loss_chart = QChartView(chart, self)
        self.loss_chart.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.loss_chart.setMinimumHeight(180)

        form = QFormLayout()
        form.addRow("Parent model", self.parent_combo)
        form.addRow("Training data", self.data_combo)
        form.addRow("Preset", self.preset_combo)
        form.addRow("", self.weight_checkbox)
        form.addRow("New model name", self.name_edit)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Fine-tune a model on the approved labels", self))
        layout.addLayout(form)
        layout.addWidget(self.summary_label)
        buttons = QHBoxLayout()
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.cancel_button)
        layout.addLayout(buttons)
        layout.addWidget(self.progress_bar)
        layout.addWidget(self.loss_chart)
        layout.addWidget(self.result_label)

        self._timer = QTimer(self)
        self._timer.setInterval(_POLL_MS)
        self._timer.timeout.connect(self._poll)

        self.parent_combo.currentIndexChanged.connect(self._on_parent_changed)
        self.data_combo.currentIndexChanged.connect(self.refresh)
        self.preset_combo.currentIndexChanged.connect(self.refresh)
        self.weight_checkbox.toggled.connect(self.refresh)
        self.name_edit.textChanged.connect(self.refresh)
        self.start_button.clicked.connect(self.start)
        self.cancel_button.clicked.connect(self.runner.cancel)
        selection = getattr(workspace, "selection_panel", None)
        if selection is not None:  # the windows are created by these buttons; refresh when they close
            selection.review_button.clicked.connect(self._watch_windows)
            selection.label_button.clicked.connect(self._watch_windows)
        self.refresh_models()

    # --- defaults -----------------------------------------------------------------------

    def _ask_confirm(self, message: str) -> bool:
        return QMessageBox.question(self, "Fine-tune on the CPU?", message) == QMessageBox.StandardButton.Yes

    def _default_name(self) -> str:
        suffix = f"-ft-{datetime.now():%Y%m%d-%H%M}"
        room = _MAX_NAME - len(suffix) - 3  # leaves space for a "-NN" collision suffix
        stem = self.parent_combo.currentText()[:room].rstrip("-._") + suffix
        try:
            return free_model_name(self.library, stem)
        except ModelError:
            return stem

    def _resolved_device(self) -> DeviceInfo:
        """The given device, else what the job will pick (probed once)."""
        if self._resolved is None:
            self._resolved = select_device()
        return self._resolved

    def _device_text(self) -> str:
        return self._resolved_device().description

    def _device_id(self) -> str | None:
        return (self.device.device or None) if self.device is not None else None

    # --- state --------------------------------------------------------------------------

    def refresh_models(self, *_args) -> None:
        """Reload the parent list (keeping the selection when it still exists, else the library default) and the
        availability of the full-set option, then re-plan."""
        if self._active:
            return
        keep = self.parent_combo.currentText()
        try:
            names = [m.name for m in self.library.list()]
            default = self.library.default()
        except ModelError:
            names, default = [], None
        self.parent_combo.blockSignals(True)
        self.parent_combo.clear()
        self.parent_combo.addItems(names)
        want = keep if keep in names else (default.name if default is not None else None)
        if want in names:
            self.parent_combo.setCurrentIndex(names.index(want))
        self.parent_combo.blockSignals(False)
        self._set_full_availability()
        if self.name_edit.text() in ("", self._auto_name):
            self._auto_name = self._default_name()
            self.name_edit.blockSignals(True)
            self.name_edit.setText(self._auto_name)
            self.name_edit.blockSignals(False)
        self.refresh()

    def _full_set_dir(self):
        saved = load_settings().full_set_dir
        return saved if saved else default_full_set_dir(self.library)

    def _set_full_availability(self) -> None:
        try:
            _path, reason = full_set_status(self._full_set_dir())
        except ModelError as exc:
            reason = str(exc)
        item = self.data_combo.model().item(self.data_combo.findData("full"))
        item.setEnabled(not reason)
        item.setData(f"Full base training set unavailable: {reason}" if reason else "", Qt.ItemDataRole.ToolTipRole)
        if reason and self.data_combo.currentData() == "full":
            self.data_combo.setCurrentIndex(0)
        self._full_reason = reason

    def _on_parent_changed(self, *_args) -> None:
        if self.name_edit.text() in ("", self._auto_name):
            self._auto_name = self._default_name()
            self.name_edit.setText(self._auto_name)  # triggers refresh
        else:
            self.refresh()

    def _settings(self) -> FineTuneSettings:
        return FineTuneSettings(
            name=self.name_edit.text().strip(), preset=self.preset_combo.currentData(),
            training_data=self.data_combo.currentData(),
            full_set_dir=load_settings().full_set_dir or None,
            weight_new_labels=self.weight_checkbox.isEnabled() and self.weight_checkbox.isChecked(),
        )

    def _update_weight_checkbox(self) -> None:
        """Weighting needs other training data to weigh the new labels against: off for "New labels only"."""
        available = self.data_combo.currentData() != "none"
        self.weight_checkbox.setEnabled(available)
        self.weight_checkbox.setToolTip(WEIGHT_TIP if available else WEIGHT_OFF_TIP)

    def refresh(self, *_args) -> None:
        """Re-plan from the current choices; sets the summary and whether Start is possible."""
        if self._active:
            return
        self._plan = None
        self._update_weight_checkbox()
        parent_name = self.parent_combo.currentText()
        try:
            if not parent_name:
                raise ModelError("Add a model in the Models tab to fine-tune.")
            plan = plan_fine_tune(self.workspace.project, self.library.get(parent_name), self.library, self._settings())
        except (ModelError, ValueError) as exc:
            self.summary_label.setText(str(exc) or type(exc).__name__)
            self.start_button.setEnabled(False)
            return
        self._plan = plan
        estimate = format_estimate(plan.estimate_seconds(self._resolved_device().device))
        weight = f" · new labels x{plan.repeat_new}" if plan.repeat_new > 1 else ""
        text = (f"{plan.n_approved} approved labels: {plan.n_train_new} for training, {plan.n_test} held out · "
                f"{plan.n_extra} extra frames{weight} · {plan.epochs} epoch{'' if plan.epochs == 1 else 's'} · "
                f"{estimate} on {self._device_text()}")
        if self._full_reason:
            text += f" (full base training set unavailable: {self._full_reason})"
        self.summary_label.setText(text)
        self.start_button.setEnabled(True)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh_models()

    # --- label windows ------------------------------------------------------------------

    def _watch_windows(self, *_args) -> None:
        selection = self.workspace.selection_panel
        for window in (selection.review_grid, selection.labeling_window):
            if window is not None and id(window) not in self._watched:
                self._watched.add(id(window))
                window.installEventFilter(self)
                window.destroyed.connect(lambda *_a, key=id(window): self._watched.discard(key))

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Hide:
            QTimer.singleShot(0, self.refresh)  # after the window finished saving
        return False

    # --- run ----------------------------------------------------------------------------

    def start(self) -> None:
        plan = self._plan
        if self._active or plan is None:
            return
        device = self._device_id()
        if self._resolved_device().device == "cpu":
            estimate = format_estimate(plan.estimate_seconds("cpu"))
            if not self.confirm(f"No GPU found. Fine-tuning on the CPU will take {estimate}. Start anyway?"):
                return
        settings = self._settings()
        parent_name = self.parent_combo.currentText()
        try:
            self.runner.submit(JOB_NAME, self.job_fn, str(self.workspace.project.folder), parent_name,
                               str(self.library.root), settings, device)
        except JobBusyError as exc:
            self.result_label.setText(str(exc))
            return
        except Exception as exc:  # noqa: BLE001  (process start failed)
            self.result_label.setText(f"Could not start the job: {exc}")
            return
        self._started = (settings.name, parent_name, plan.n_test)
        self._epochs = plan.epochs
        self._active = True
        self.start_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress_bar.setValue(0)
        self.result_label.setText("")
        self._series.clear()
        self._x_axis.setRange(0, max(1, plan.epochs))
        self._y_axis.setRange(0, 1)
        self._timer.start()
        self.jobStarted.emit()

    def _epoch_x(self, fraction: float) -> float:
        """Training spans _WRITE_END.._TRAIN_END of the job fraction: map it onto 0..epochs."""
        x = self._epochs * (fraction - _WRITE_END) / (_TRAIN_END - _WRITE_END)
        return min(max(x, 0.0), float(self._epochs))

    def _update_chart(self) -> None:
        points = [QPointF(self._epoch_x(p.fraction), p.loss) for p in self.runner.progress_log if p.loss is not None]
        self._series.replace(points)
        if points:
            self._x_axis.setRange(0, max(1, self._epochs))
            self._y_axis.setRange(0, (max(p.y() for p in points) * 1.05) or 1)

    def _poll(self) -> None:
        status = self.runner.status
        progress = self.runner.progress
        if progress is not None:
            self.progress_bar.setValue(round(progress.fraction * 100))
        self._update_chart()
        if status is JobStatus.RUNNING:
            return
        self._timer.stop()
        self._active = False
        self.cancel_button.setEnabled(False)
        self.progress_bar.setValue(0)
        _name, parent_name, n_test = self._started
        result = None
        error = None
        if status is JobStatus.FAILED:
            try:
                self.runner.result()
            except Exception as exc:  # noqa: BLE001
                error = str(exc) or type(exc).__name__
            self.result_label.setText(f"Fine-tune failed: {error}")
        else:
            result = self.runner.result() if status is JobStatus.DONE else None
            if result is None:
                self.result_label.setText("Fine-tune cancelled. No model was added.")
            else:
                self.progress_bar.setValue(100)
                text = (
                    f"New model {result.model.name}: {_px(result.heldout_error_px)} on {n_test} held-out frames "
                    f"(parent {parent_name}: {_px(result.parent_heldout_error_px)})"
                )
                reason = getattr(result, "evaluation_error", None)
                if reason:
                    text += f". Held-out scoring incomplete: {reason}"
                self.result_label.setText(text)
        self.refresh_models()
        if result is not None:
            self.modelAdded.emit(result.model)


def _px(value: float) -> str:
    """'1.23 px', or 'n/a' when the error could not be measured (NaN)."""
    return f"{value:.2f} px" if math.isfinite(value) else "n/a"
