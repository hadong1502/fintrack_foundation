"""pytest-qt smoke tests for the fintrack main window (ticket #2, spec #1 "UI")."""

from __future__ import annotations

import importlib
import inspect

TAB_TITLES = ["Annotate", "Fine-tune", "Models", "Settings", "Kinematics"]


def _main_window_class():
    return importlib.import_module("fintrack.ui").MainWindow


def _make_window(qtbot):
    window = _main_window_class()()
    qtbot.addWidget(window)
    return window


def test_main_window_takes_optional_project_and_parent():
    params = [(p.name, p.default) for p in inspect.signature(_main_window_class()).parameters.values()]
    assert params[:2] == [("project", None), ("parent", None)]


def test_main_window_is_a_qmainwindow(qtbot):
    from PySide6.QtWidgets import QMainWindow

    assert isinstance(_make_window(qtbot), QMainWindow)


def test_main_window_central_widget_is_its_tabs(qtbot):
    window = _make_window(qtbot)
    assert window.centralWidget() is window.tabs


def test_main_window_shows_the_four_tabs_in_order(qtbot):
    tabs = _make_window(qtbot).tabs
    assert [tabs.tabText(i) for i in range(tabs.count())] == TAB_TITLES
