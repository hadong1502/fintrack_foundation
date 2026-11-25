"""Application entry point: the `fintrack` command and `python -m fintrack`."""

from __future__ import annotations

import sys

import fintrack  # noqa: F401  (sets the thread limits before numpy or Qt are imported)


def main(argv: list[str] | None = None) -> int:
    """Start the Qt app and show the main window; returns the exit code of the event loop."""
    from PySide6.QtWidgets import QApplication

    from fintrack.ui import MainWindow

    args = list(sys.argv if argv is None else [sys.argv[0], *argv])
    app = QApplication.instance() or QApplication(args)
    app.setApplicationName("fintrack")
    # The start dialog (create/open a project) comes with the project ticket (#3); until then the main window
    # opens without a project.
    window = MainWindow()
    window.show()
    return app.exec()
