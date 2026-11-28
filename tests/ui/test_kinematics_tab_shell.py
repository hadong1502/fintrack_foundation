"""Acceptance tests for ticket #18 (Kinematics: interfaces and tab shell), part of #16: the Kinematics tab exists as
the last tab of a real main window with a project open, with its five regions."""

from __future__ import annotations

import importlib
import inspect

from PySide6.QtWidgets import QPushButton, QWidget

from fintrack.core import Project


def _tab_class():
    return importlib.import_module("fintrack.ui.kinematics").KinematicsTab


def _window(qtbot, tmp_path):
    from fintrack.ui import MainWindow

    window = MainWindow(Project.create(tmp_path / "p"))
    qtbot.addWidget(window)
    return window


def test_kinematics_tab_takes_project_and_optional_parent():
    params = [(p.name, p.default) for p in inspect.signature(_tab_class()).parameters.values()]
    assert params == [("project", inspect.Parameter.empty), ("parent", None)]


def test_kinematics_tab_is_a_widget():
    assert issubclass(_tab_class(), QWidget)


def test_main_window_title_list_ends_with_kinematics():
    assert importlib.import_module("fintrack.ui.main_window").TAB_TITLES[-1] == "Kinematics"


def test_kinematics_is_the_last_tab_of_a_window_with_a_project(qtbot, tmp_path):
    tabs = _window(qtbot, tmp_path).tabs
    assert tabs.tabText(tabs.count() - 1) == "Kinematics"


def test_main_window_kinematics_tab_is_a_kinematics_tab(qtbot, tmp_path):
    assert isinstance(_window(qtbot, tmp_path).kinematics_tab, _tab_class())


def test_main_window_kinematics_tab_is_the_last_tab_widget(qtbot, tmp_path):
    w = _window(qtbot, tmp_path)
    assert w.tabs.widget(w.tabs.count() - 1) is w.kinematics_tab


def test_main_window_without_project_has_no_kinematics_tab(qtbot):
    from fintrack.ui import MainWindow

    w = MainWindow()
    qtbot.addWidget(w)
    assert w.kinematics_tab is None


def test_tab_exposes_files_panel_as_widget(qtbot, tmp_path):
    assert isinstance(_window(qtbot, tmp_path).kinematics_tab.files_panel, QWidget)


def test_tab_exposes_sketch_as_widget(qtbot, tmp_path):
    assert isinstance(_window(qtbot, tmp_path).kinematics_tab.sketch, QWidget)


def test_tab_exposes_table_as_widget(qtbot, tmp_path):
    assert isinstance(_window(qtbot, tmp_path).kinematics_tab.table, QWidget)


def test_tab_exposes_plot_as_widget(qtbot, tmp_path):
    assert isinstance(_window(qtbot, tmp_path).kinematics_tab.plot, QWidget)


def test_tab_exposes_export_button_as_push_button(qtbot, tmp_path):
    assert isinstance(_window(qtbot, tmp_path).kinematics_tab.export_button, QPushButton)


def test_tab_regions_are_four_distinct_widgets(qtbot, tmp_path):
    t = _window(qtbot, tmp_path).kinematics_tab
    assert len({id(t.files_panel), id(t.sketch), id(t.table), id(t.plot)}) == 4


def test_tab_regions_are_inside_the_tab(qtbot, tmp_path):
    t = _window(qtbot, tmp_path).kinematics_tab
    assert all(t.isAncestorOf(w) for w in (t.files_panel, t.sketch, t.table, t.plot, t.export_button))
