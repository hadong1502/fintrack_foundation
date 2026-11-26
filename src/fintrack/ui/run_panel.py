"""Run panel on the Annotate tab: output folder, options, Run/Cancel, progress and results (ticket #12 task 4)."""

from __future__ import annotations

from dataclasses import replace
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QHBoxLayout, QLabel, QListWidget, QMessageBox, QProgressBar, QPushButton, QVBoxLayout,
    QWidget,
)

from fintrack.core import DeviceInfo, ModelLibrary
from fintrack.core.annotate import output_paths, run_annotation, split_progress
from fintrack.core.errors import JobBusyError
from fintrack.core.jobs import JobRunner, JobStatus
from fintrack.ui.status import SAVE_ERRORS, show_status

JOB_NAME = "Annotation run"
_POLL_MS = 100
_REASONS = ("Tick the videos to annotate", "Add a model in the Models tab")


class RunPanel(QWidget):
    """Runs the model on the ticked videos as a background job and shows its progress and results."""

    jobStarted = Signal()
    jobFinished = Signal(object)  # list[VideoResult] or None

    def __init__(self, workspace, library: ModelLibrary, runner: JobRunner, device: DeviceInfo | None = None,
                 job_fn: Callable = run_annotation, choose_folder: Callable[[], str | None] | None = None,
                 confirm: Callable[[str], bool] | None = None, clock: Callable[[], float] = time.monotonic, parent=None):
        super().__init__(parent)
        self.workspace = workspace
        self.library = library
        self.runner = runner
        self.device = device
        self.job_fn = job_fn
        self.choose_folder = choose_folder if choose_folder is not None else self._ask_folder
        self.confirm = confirm if confirm is not None else self._ask_confirm
        self.clock = clock  # seconds; replaceable in tests
        self._first_progress: tuple[float, float] | None = None  # (clock, fraction) of the first message
        self._started_settings: dict = {}
        self._started_date = ""
        self._active = False  # this panel's job is running
        self._videos: list[Path] = []
        self._folder = ""
        self._model_name = ""

        settings = workspace.project.annotation_settings()
        self.labeled_video_box = QCheckBox("Labeled video", self)
        self.labeled_video_box.setChecked(settings.labeled_video)
        self.quality_report_box = QCheckBox("Quality report", self)
        self.quality_report_box.setChecked(settings.quality_report)
        self.run_button = QPushButton("Run…", self)
        self.cancel_button = QPushButton("Cancel", self)
        self.cancel_button.setEnabled(False)
        self.video_progress = QProgressBar(self)
        self.overall_progress = QProgressBar(self)
        for bar in (self.video_progress, self.overall_progress):
            bar.setRange(0, 100)
        self.status_label = QLabel("", self)
        self.status_label.setWordWrap(True)
        self.results_list = QListWidget(self)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Annotate the ticked videos", self))
        layout.addWidget(self.labeled_video_box)
        layout.addWidget(self.quality_report_box)
        buttons = QHBoxLayout()
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.cancel_button)
        layout.addLayout(buttons)
        layout.addWidget(self.video_progress)
        layout.addWidget(self.overall_progress)
        layout.addWidget(self.status_label)
        layout.addWidget(self.results_list)

        self._timer = QTimer(self)
        self._timer.setInterval(_POLL_MS)
        self._timer.timeout.connect(self._poll)

        self.labeled_video_box.toggled.connect(self._save_options)
        self.quality_report_box.toggled.connect(self._save_options)
        self.run_button.clicked.connect(self.run)
        self.cancel_button.clicked.connect(self.runner.cancel)
        workspace.videos.tickedChanged.connect(self._update_state)
        box = workspace.demo_panel.model_box
        box.currentIndexChanged.connect(self._update_state)
        model = box.model()
        for sig in (model.rowsInserted, model.rowsRemoved, model.modelReset):
            sig.connect(self._update_state)
        self._update_state()

    # --- defaults -----------------------------------------------------------------------

    def _ask_folder(self) -> str | None:
        folder = QFileDialog.getExistingDirectory(self, "Output folder")
        return folder or None

    def _ask_confirm(self, message: str) -> bool:
        return QMessageBox.question(self, "Overwrite?", message) == QMessageBox.StandardButton.Yes

    # --- state --------------------------------------------------------------------------

    def _save_options(self, *_args) -> None:
        project = self.workspace.project
        try:
            project.set_annotation_settings(replace(
                project.annotation_settings(),
                labeled_video=self.labeled_video_box.isChecked(),
                quality_report=self.quality_report_box.isChecked(),
            ))
        except SAVE_ERRORS as exc:
            show_status(self, f"Could not save the run options: {exc}")

    def _update_state(self, *_args) -> None:
        if self._active:
            return
        if not self.workspace.videos.ticked_ids():
            self.run_button.setEnabled(False)
            self.status_label.setText(_REASONS[0])
        elif not self.workspace.demo_panel.model_box.currentText():
            self.run_button.setEnabled(False)
            self.status_label.setText(_REASONS[1])
        else:
            self.run_button.setEnabled(True)
            if self.status_label.text() in _REASONS:
                self.status_label.setText("")

    # --- run ----------------------------------------------------------------------------

    def run(self) -> None:
        project = self.workspace.project
        if self.runner.status is JobStatus.RUNNING:  # before any dialog
            self.status_label.setText(f"A job is already running: {self.runner.name}")
            return
        ids = self.workspace.videos.ticked_ids()
        name = self.workspace.demo_panel.model_box.currentText()
        if not ids or not name:
            self._update_state()
            return
        folder = self.choose_folder()
        if not folder:
            return
        settings = project.annotation_settings()
        paths = [Path(project.video(i).path) for i in ids]
        wanted = ["h5", "csv", "json"] + (["labeled"] if settings.labeled_video else []) + (
            ["quality"] if settings.quality_report else [])
        existing = [p[k] for p in output_paths(paths, folder) for k in wanted if p[k].exists()]
        if existing and not self.confirm(f"{len(existing)} output files already exist in {folder}. Overwrite?"):
            return
        try:
            model = self.library.get(name)
            videos = [(str(p), project.recipe(i)) for p, i in zip(paths, ids)]
            Path(folder).mkdir(parents=True, exist_ok=True)
            device = (self.device.device or None) if self.device is not None else None
            self.runner.submit(JOB_NAME, self.job_fn, videos, model, str(folder), settings, device)
        except JobBusyError as exc:
            self.status_label.setText(str(exc))
            return
        except Exception as exc:  # noqa: BLE001  (unknown model, folder not writable, process start failed)
            self.status_label.setText(f"Could not start the job: {exc}")
            return
        self._videos, self._folder, self._model_name = paths, str(folder), name
        self._started_settings = settings.to_dict()
        self._started_date = datetime.now().isoformat(timespec="seconds")
        self._first_progress = None
        self._active = True
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.results_list.clear()
        self.video_progress.setValue(0)
        self.overall_progress.setValue(0)
        self.status_label.setText("Starting...")
        self._timer.start()
        self.jobStarted.emit()

    def _poll(self) -> None:
        status = self.runner.status
        if status is JobStatus.RUNNING:
            progress = self.runner.progress
            if progress is not None:
                _index, frac = split_progress(progress.fraction, len(self._videos))
                self.video_progress.setValue(round(frac * 100))
                self.overall_progress.setValue(round(progress.fraction * 100))
                self.status_label.setText(progress.message + self._estimate(progress.fraction))
            return
        self._timer.stop()
        self._active = False
        self.cancel_button.setEnabled(False)
        results = None
        error = None
        if status is JobStatus.FAILED:
            try:
                self.runner.result()
            except Exception as exc:  # noqa: BLE001
                error = str(exc) or type(exc).__name__
            self.status_label.setText(f"Failed - {error}")
        else:
            results = self.runner.result()
            self._show_results(results)
            ok = sum(1 for r in results if r.ok)
            if status is JobStatus.DONE:
                self.video_progress.setValue(100)
                self.overall_progress.setValue(100)
                self.status_label.setText(f"Done: {ok} ok, {len(results) - ok} failed")
            else:
                self.status_label.setText(f"Cancelled: {ok} of {len(self._videos)} done")
        try:
            self._record(status.value, results or [], error)
        except Exception as exc:  # noqa: BLE001  (e.g. the project file cannot be written)
            self.status_label.setText(f"Could not save run history: {exc}")
        self._update_state()
        self.jobFinished.emit(results)

    def _estimate(self, fraction: float) -> str:
        """' - about 3 min left' from the progress rate since the first message; '' before 5% progress."""
        now = self.clock()
        if self._first_progress is None:
            self._first_progress = (now, fraction)
        t0, f0 = self._first_progress
        if fraction < 0.05 or fraction <= f0 or now <= t0:
            return ""
        seconds = (now - t0) * (1.0 - fraction) / (fraction - f0)
        if seconds < 60:
            return " - less than a minute left"
        minutes = round(seconds / 60)
        if minutes < 90:
            return f" - about {minutes} min left"
        return f" - about {minutes // 60} h {minutes % 60} min left"

    def _row_names(self) -> list[str]:
        """File names, or the output stem (v, v_2 ...) for names that occur more than once in this run."""
        names = [Path(p).name for p in self._videos]
        if len(set(n.casefold() for n in names)) == len(names):
            return names
        stems = [paths["h5"].name.removesuffix("_fintrack.h5") for paths in output_paths(self._videos, self._folder)]
        return [stem if names.count(n) > 1 else n for n, stem in zip(names, stems)]

    def _show_results(self, results) -> None:
        self.results_list.clear()
        names = self._row_names()
        for i, r in enumerate(results):
            name = names[i] if i < len(names) else Path(r.video).name
            if r.ok:
                text = f"{name}: ok - {r.error}" if r.error else f"{name}: ok"
            elif r.error == "cancelled":
                text = f"{name}: cancelled"
            else:
                text = f"{name}: failed - {r.error}"
            self.results_list.addItem(text)

    def record_interrupted(self) -> None:
        """Record this panel's running job in the history as cancelled; call after the job was shut down."""
        if not self._active:
            return
        status = self.runner.status
        if status in (JobStatus.DONE, JobStatus.CANCELLED):
            self._poll()  # finished by itself: the normal path records it
            return
        self._timer.stop()
        self._active = False
        self.cancel_button.setEnabled(False)
        self.status_label.setText("Cancelled")
        try:
            self._record("cancelled", [], None)
        except Exception:  # noqa: BLE001  (the window is closing: nothing to show)
            pass

    def _record(self, status: str, results, error: str | None) -> None:
        project = self.workspace.project
        project.add_run({
            "date": self._started_date,
            "model": self._model_name,
            "output_dir": self._folder,
            "videos": [str(p) for p in self._videos],
            "status": status,
            "error": error,
            "results": [{"video": str(r.video), "ok": r.ok, "error": r.error} for r in results],
            "settings": self._started_settings,
        })
