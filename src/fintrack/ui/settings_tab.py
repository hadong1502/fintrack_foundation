"""The Settings tab: device, full base training set folder, default filters."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget


class SettingsTab(QWidget):
    settingsSaved = Signal(object)  # emits AppSettings

    def __init__(self, library=None, parent=None):
        super().__init__(parent)
        raise NotImplementedError
