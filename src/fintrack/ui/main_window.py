"""The main window: one tab per workflow (Annotate, Fine-tune, Models, Settings)."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QMainWindow, QTabWidget, QWidget

if TYPE_CHECKING:
    from fintrack.core import Project
    from fintrack.ui.workspace import VideoWorkspace

TAB_TITLES = ("Annotate", "Fine-tune", "Models", "Settings")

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

    def __init__(self, project: Project | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.project = project
        self.setWindowTitle("fintrack" if project is None else f"fintrack - {project.name}")
        self.tabs = QTabWidget(self)
        self.annotate_workspace: VideoWorkspace | None = None
        self.finetune_workspace: VideoWorkspace | None = None
        for title in TAB_TITLES:
            self.tabs.addTab(self._tab_content(title), title)
        self.setCentralWidget(self.tabs)
        if self.annotate_workspace is not None and self.finetune_workspace is not None:
            annotate, finetune = self.annotate_workspace.videos, self.finetune_workspace.videos
            annotate.videosChanged.connect(finetune.refresh)
            finetune.videosChanged.connect(annotate.refresh)
        self.resize(1200, 800)

        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        _open_windows[id(self)] = self
        self.destroyed.connect(partial(_forget_window, id(self)))

    def closeEvent(self, event) -> None:
        for workspace in (self.annotate_workspace, self.finetune_workspace):
            if workspace is not None:
                workspace.shutdown()
        super().closeEvent(event)

    def _tab_content(self, title: str) -> QWidget:
        if self.project is not None and title in ("Annotate", "Fine-tune"):
            from fintrack.ui.workspace import VideoWorkspace

            workspace = VideoWorkspace(self.project)
            if title == "Annotate":
                self.annotate_workspace = workspace
            else:
                self.finetune_workspace = workspace
            return workspace
        return _placeholder(title)


def _forget_window(key: int, *_signal_args) -> None:
    _open_windows.pop(key, None)
