"""The main window: one tab per workflow (Annotate, Fine-tune, Models, Settings)."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Callable

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QLabel, QMainWindow, QMessageBox, QTabWidget, QWidget

from fintrack.core.jobs import JobRunner, JobStatus

if TYPE_CHECKING:
    from fintrack.core import DeviceInfo, ModelLibrary, Project
    from fintrack.ui.workspace import VideoWorkspace

TAB_TITLES = ("Annotate", "Fine-tune", "Models", "Settings", "Kinematics")

# Open main windows, keyed by id. A main window stays alive until it is closed, even when the code that opened
# it (e.g. the start dialog) drops its reference; closing deletes it and removes it from here.
_open_windows: dict[int, MainWindow] = {}


def _placeholder(title: str) -> QWidget:
    """Stand-in tab content until the ticket that builds the tab lands."""
    label = QLabel(f"{title}: coming soon")
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    return label


class MainWindow(QMainWindow):
    """Main window whose central widget is the tab widget `tabs`."""

    def __init__(
        self,
        project: Project | None = None,
        parent: QWidget | None = None,
        *,
        library: ModelLibrary | None = None,
        device: DeviceInfo | None = None,
    ):
        super().__init__(parent)
        self.project = project
        self.library = library
        self.device = device
        self.models_tab = None
        self.kinematics_tab = None
        self.jobs = JobRunner()  # one background job at a time per window
        self.confirm_close: Callable[[str], bool] = self._ask_close  # replaceable in tests
        self.setWindowTitle("fintrack" if project is None else f"fintrack - {project.name}")
        self.tabs = QTabWidget(self)
        self.annotate_workspace: VideoWorkspace | None = None
        self.finetune_workspace: VideoWorkspace | None = None
        for title in TAB_TITLES:
            self.tabs.addTab(self._tab_content(title), title)
        self.setCentralWidget(self.tabs)
        self.device_label = QLabel("Device: not checked" if device is None else f"Device: {device.description}")
        self.job_label = QLabel("Job: idle")
        self.statusBar().addPermanentWidget(self.job_label)
        self._job_timer = QTimer(self)
        self._job_timer.setInterval(100)
        self._job_timer.timeout.connect(self._update_job_label)
        self.statusBar().addPermanentWidget(self.device_label)
        if self.annotate_workspace is not None and self.finetune_workspace is not None:
            annotate, finetune = self.annotate_workspace.videos, self.finetune_workspace.videos
            annotate.videosChanged.connect(finetune.refresh)
            finetune.videosChanged.connect(annotate.refresh)
        if self.annotate_workspace is not None and self.annotate_workspace.run_panel is not None:
            self.annotate_workspace.run_panel.jobStarted.connect(self.watch_jobs)
        if self.models_tab is not None and self.annotate_workspace is not None and self.annotate_workspace.demo_panel:
            self.models_tab.modelsChanged.connect(self.annotate_workspace.demo_panel.refresh_models)
        selection = None if self.finetune_workspace is None else self.finetune_workspace.selection_panel
        if selection is not None and self.models_tab is not None:
            self.models_tab.modelsChanged.connect(selection.refresh)  # Auto-adjust follows the default model
        panel = None if self.finetune_workspace is None else self.finetune_workspace.finetune_panel
        if panel is not None:
            panel.jobStarted.connect(self.watch_jobs)
            if self.models_tab is not None:
                panel.modelAdded.connect(lambda _model: self.models_tab.refresh())
            if selection is not None:
                panel.modelAdded.connect(lambda _model: selection.refresh())
                self.models_tab.modelsChanged.connect(panel.refresh_models)
            if self.annotate_workspace is not None and self.annotate_workspace.demo_panel:
                panel.modelAdded.connect(lambda _model: self.annotate_workspace.demo_panel.refresh_models())
        self.resize(1200, 800)

        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        _open_windows[id(self)] = self
        self.destroyed.connect(partial(_forget_window, id(self)))

    def watch_jobs(self) -> None:
        """Keep `job_label` current while a job runs; call after submitting one."""
        self._job_timer.start()
        self._update_job_label()

    def _update_job_label(self) -> None:
        jobs = self.jobs
        status, name = jobs.status, jobs.name
        if status is JobStatus.IDLE:
            text = "Job: idle"
        elif status is JobStatus.RUNNING:
            progress = jobs.progress
            text = f"{name}: starting" if progress is None else (
                f"{name}: {round(progress.fraction * 100)}%" + (f" - {progress.message}" if progress.message else "")
            )
        elif status is JobStatus.CANCELLED:
            text = f"{name}: cancelled"
        elif status is JobStatus.FAILED:
            try:
                jobs.result()
                text = f"{name}: failed"
            except Exception as exc:  # noqa: BLE001
                text = f"{name}: failed - {exc}"
        else:
            value = jobs.result()
            if isinstance(value, list) and value and all(hasattr(r, "ok") for r in value):
                ok = sum(1 for r in value if r.ok)
                text = f"{name}: done ({ok} ok, {len(value) - ok} failed)"
            else:
                text = f"{name}: done"
        self.job_label.setText(text)
        if status is not JobStatus.RUNNING:
            self._job_timer.stop()  # the final text stays until the next job

    def _ask_close(self, message: str) -> bool:
        return QMessageBox.question(self, "Quit?", message) == QMessageBox.StandardButton.Yes

    def closeEvent(self, event) -> None:
        if self.jobs.status is JobStatus.RUNNING:
            name = (self.jobs.name or "A job").strip()
            label = name[:1].lower() + name[1:]
            if not self.confirm_close(f"{'An' if label[:1] in 'aeiou' else 'A'} {label} is in progress. Stop it and quit?"):
                event.ignore()
                return
        self._job_timer.stop()
        if self.kinematics_tab is not None:
            try:
                self.kinematics_tab.flush()
            except Exception:  # noqa: BLE001  # closing must go on
                pass
        try:
            self.jobs.shutdown()
            run_panel = None if self.annotate_workspace is None else self.annotate_workspace.run_panel
            if run_panel is not None:
                run_panel.record_interrupted()
        finally:
            for workspace in (self.annotate_workspace, self.finetune_workspace):
                if workspace is not None:
                    workspace.shutdown()
            if self.project is not None:
                self.project.close()  # release the project lock: another fintrack window may open it now
        super().closeEvent(event)

    def _tab_content(self, title: str) -> QWidget:
        if self.project is not None and title in ("Annotate", "Fine-tune"):
            from fintrack.ui.workspace import VideoWorkspace

            workspace = VideoWorkspace(
                self.project, library=self.library, device=self.device, demo=(title == "Annotate"),
                selection=(title == "Fine-tune"), runner=self.jobs,
            )
            if title == "Annotate":
                self.annotate_workspace = workspace
            else:
                self.finetune_workspace = workspace
            return workspace
        if self.library is not None and title == "Models":
            from fintrack.ui.models_tab import ModelsTab

            self.models_tab = ModelsTab(self.library)
            return self.models_tab
        if title == "Settings":
            from fintrack.ui.settings_tab import SettingsTab

            return SettingsTab(self.library)
        if self.project is not None and title == "Kinematics":
            from fintrack.ui.kinematics import KinematicsTab

            self.kinematics_tab = KinematicsTab(self.project)
            return self.kinematics_tab
        return _placeholder(title)


def _forget_window(key: int, *_signal_args) -> None:
    _open_windows.pop(key, None)
