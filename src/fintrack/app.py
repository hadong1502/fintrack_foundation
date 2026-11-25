"""Application entry point: the `fintrack` command and `python -m fintrack`."""

from __future__ import annotations

import sys


def _start(folder: str | None):
    """Return (project, dialog): a project opened from `folder`, else a start dialog (with the error, if any)."""
    from fintrack.core import Project, ProjectError
    from fintrack.ui.start_dialog import StartDialog

    if folder is not None:
        try:
            return Project.open(folder), None
        except ProjectError as err:
            dialog = StartDialog()
            dialog.error_label.setText(str(err))
            return None, dialog
    return None, StartDialog()


def main(argv: list[str] | None = None) -> int:
    """Start the Qt app; an optional first argument is a project folder to open directly.

    Returns the exit code of the event loop, or 0 if the start dialog is cancelled.
    """
    from PySide6.QtWidgets import QApplication, QDialog

    from fintrack.ui import MainWindow

    args = list(sys.argv if argv is None else [sys.argv[0], *argv])
    app = QApplication.instance() or QApplication(args)
    app.setApplicationName("fintrack")

    project, dialog = _start(args[1] if len(args) > 1 else None)
    if project is None:
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return 0
        project = dialog.project
    window = MainWindow(project)
    window.show()
    return app.exec()
