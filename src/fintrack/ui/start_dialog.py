"""Start dialog: create or open a fintrack project."""

from __future__ import annotations

import os

from PySide6.QtWidgets import QDialog, QFileDialog, QLabel, QPushButton, QVBoxLayout

from fintrack.core import Project, ProjectError


class StartDialog(QDialog):
    """Asks for a project folder to create or open; `project` is set once accepted."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("fintrack")
        self.project: Project | None = None

        self.new_button = QPushButton("New project…")
        self.open_button = QPushButton("Open project…")
        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #b00020;")

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Create a new project or open an existing one."))
        layout.addWidget(self.new_button)
        layout.addWidget(self.open_button)
        layout.addWidget(self.error_label)

        self.new_button.clicked.connect(self._on_new_clicked)
        self.open_button.clicked.connect(self._on_open_clicked)

    def create_project(self, folder: str | os.PathLike, name: str | None = None) -> bool:
        return self._accept_with(lambda: Project.create(folder, name))

    def open_project(self, folder: str | os.PathLike) -> bool:
        return self._accept_with(lambda: Project.open(folder))

    def _accept_with(self, make_project) -> bool:
        try:
            self.project = make_project()
        except ProjectError as err:
            self.error_label.setText(str(err))
            return False
        self.error_label.setText("")
        self.accept()
        return True

    def _on_new_clicked(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose a folder for the new project")
        if folder:
            self.create_project(folder)

    def _on_open_clicked(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose a project folder")
        if folder:
            self.open_project(folder)
