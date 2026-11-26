"""A main window stays open until it is closed, even when its opener drops the reference (ticket #2)."""

from __future__ import annotations

import gc
import weakref

from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication

from fintrack.ui import MainWindow


def test_main_window_outlives_a_dropped_reference(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    tabs = window.tabs
    del window
    gc.collect()
    assert tabs.count() == 5


def test_closed_main_window_is_released(qtbot):
    window = MainWindow()
    ref = weakref.ref(window)
    window.close()
    del window
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QApplication.processEvents()
    gc.collect()
    assert ref() is None
