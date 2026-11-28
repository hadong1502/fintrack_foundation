"""UX round P1 (#16): the files, sketch and table regions sit in a scroll area (not the plot), file names wrap, controls are labelled."""

from __future__ import annotations

import pytest
from kinematics_pose_helpers import project_with_history, write_dlc
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QLabel, QScrollArea, QSpinBox, QWidget

from fintrack.ui.kinematics import KinematicsTab


def _tab(qtbot, tmp_path, external=None, fps=25.0):
    project, _ids, _ = project_with_history(tmp_path)
    tab = KinematicsTab(project)
    qtbot.addWidget(tab)
    if external:
        tab.files_panel.ask_fps = lambda p: fps
        tab.files_panel.add_files([write_dlc(tmp_path / external)])
    return tab


def _scroll_ancestor(w: QWidget):
    p = w.parentWidget()
    while p is not None:
        if isinstance(p, QScrollArea):
            return p
        p = p.parentWidget()
    return None


def test_files_sketch_table_regions_are_inside_a_scroll_area(qtbot, tmp_path):
    tab = _tab(qtbot, tmp_path)
    areas = []
    for region in (tab.files_panel, tab.sketch, tab.table):
        area = _scroll_ancestor(region)
        assert area is not None
        assert tab.isAncestorOf(area)
        areas.append(area)
    assert len({id(a) for a in areas}) == 3
    # user decision (UX tweaks): the plot region is not scrolled; the plot scales with it instead
    assert _scroll_ancestor(tab.plot) is None


def test_long_file_name_wraps_and_shows_full_path(qtbot, tmp_path):
    name = "a_very_long_pose_file_name_" * 4 + "DLC_resnet50.csv"
    (tmp_path / "sub").mkdir()
    tab = _tab(qtbot, tmp_path, external=f"sub/{name}")
    tab.resize(900, 600)
    tab.show()
    panel = tab.files_panel
    path = next(e.path for e in panel.entries() if e.source == "external")
    labels = [lb for lb in panel.findChildren(QLabel) if lb.toolTip() == str(path)]
    assert len(labels) == 1
    lb = labels[0]
    assert lb.wordWrap()
    # wrapping happens inside the label: its height for a narrow width exceeds one line
    one_line = lb.fontMetrics().lineSpacing()
    assert lb.heightForWidth(120) > 2 * one_line
    # and the text is not cut: the full name is still in the label (breakable only by invisible spaces)
    assert lb.text().replace("\u200b", "") == name


def test_narrow_files_region_wraps_rows_before_scrolling(qtbot, tmp_path):
    tab = _tab(qtbot, tmp_path, external="ext.csv")
    tab.resize(1200, 700)
    tab.show()
    area = _scroll_ancestor(tab.files_panel)
    qtbot.waitUntil(lambda: area.isVisible())
    row = tab.files_panel.findChildren(QWidget, "poseFileRow")[-1]
    wide = row.layout().heightForWidth(1000)
    narrow = row.layout().heightForWidth(250)
    assert narrow > wide


def _unlabelled(root):
    labels = root.findChildren(QLabel)
    controls = [w for kind in (QComboBox, QSpinBox, QDoubleSpinBox) for w in root.findChildren(kind)]
    controls = [w for w in controls if w.objectName() != "qt_spinbox_lineedit"]
    assert controls
    return [
        type(w).__name__
        for w in controls
        if not [lb for lb in labels if lb.buddy() is w and lb.text().strip()]
    ]


def test_every_files_panel_control_has_a_label(qtbot, tmp_path):
    tab = _tab(qtbot, tmp_path, external="ext.csv")
    assert _unlabelled(tab.files_panel) == []


def test_every_combo_and_spin_box_in_the_tab_has_a_label(qtbot, tmp_path):
    tab = _tab(qtbot, tmp_path, external="ext.csv")
    assert _unlabelled(tab) == []


def test_files_panel_labels_use_plain_captions(qtbot, tmp_path):
    tab = _tab(qtbot, tmp_path, external="ext.csv")
    texts = {lb.text() for lb in tab.files_panel.findChildren(QLabel)}
    assert {"Run:", "Likelihood cut-off:"} <= texts
    assert any(t.startswith("Window") or t.startswith("From") for t in texts)


