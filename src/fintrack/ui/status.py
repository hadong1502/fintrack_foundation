"""Show a message in the status bar of the main window that holds a widget."""

from __future__ import annotations

from PySide6.QtWidgets import QMainWindow, QWidget

from fintrack.core import FintrackError

SAVE_ERRORS = (FintrackError, OSError)  # what a project save can raise: ProjectError, a locked or missing file


def show_status(widget: QWidget, message: str) -> None:
    """The message in the status bar of `widget`'s main window; nothing when the widget is not in one."""
    window = widget.window()
    if isinstance(window, QMainWindow):
        window.statusBar().showMessage(message)
