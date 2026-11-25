"""Filter panel and flagged points on the Annotate tab (ticket #7 task 3; spec #7)."""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor

from synthetic import write_avi
from fakes import FakePredictor

from fintrack.core import (
    DEFAULT_MAX_SPEED,
    KEYPOINT_COLORS,
    KEYPOINTS,
    AnnotationSettings,
    FilterSettings,
    ModelLibrary,
    Project,
    write_model_package,
)
from fintrack.ui import FilterPanel, MainWindow
from fintrack.ui.workspace import VideoWorkspace

FLAG_ROLE = Qt.ItemDataRole.UserRole + 1


def _library(tmp_path):
    lib = ModelLibrary(tmp_path / "lib")
    src = tmp_path / "src_m1"
    src.mkdir(parents=True, exist_ok=True)
    (src / "weights.bin").write_bytes(b"weights")
    (src / "config.txt").write_bytes(b"method: dummy\n")
    pkg = tmp_path / "pkgs" / "m1"
    pkg.parent.mkdir(parents=True, exist_ok=True)
    write_model_package(pkg, name="m1", weights=src / "weights.bin", config=src / "config.txt")
    lib.import_package(pkg)
    lib.set_default("m1")
    return lib


@pytest.fixture
def project(tmp_path):
    project = Project.create(tmp_path / "proj")
    project.video_ids = project.add_videos([write_avi(tmp_path / "v0.avi", n=25)])
    return project


@pytest.fixture
def demo(qtbot, tmp_path, project):
    """(workspace, fake predictor) with the one video selected and a FakePredictor factory."""
    workspace = VideoWorkspace(project, library=_library(tmp_path), demo=True)
    qtbot.addWidget(workspace)
    fake = FakePredictor()
    workspace.demo_panel._factory = lambda info, device: fake
    workspace.videos.set_current(project.video_ids[0])
    return workspace, fake


def test_filter_panel_defaults(qtbot, project):
    panel = FilterPanel(project)
    qtbot.addWidget(panel)
    assert (
        panel.tail_chain_box.isChecked(),
        panel.cutoff_box.isChecked(),
        panel.cutoff_spin.value(),
        panel.action_box.currentText(),
        panel.speed_box.isChecked(),
        panel.gap_spin.value(),
        panel.speed_spin.value(),
    ) == (True, True, 0.60, "Flag", False, 5, float(DEFAULT_MAX_SPEED))
    assert DEFAULT_MAX_SPEED == 50.0  # brief: speed spin 50.0 on a new project


def test_changes_saved_in_project(qtbot, project):
    panel = FilterPanel(project)
    qtbot.addWidget(panel)
    panel.speed_spin.setValue(30)
    panel.speed_box.setChecked(True)
    panel.cutoff_spin.setValue(0.7)
    panel.action_box.setCurrentIndex(panel.action_box.findText("Remove"))
    reopened = Project.open(project.folder)
    assert reopened.annotation_settings() == AnnotationSettings(
        tail_chain=True, filters=FilterSettings(0.7, "remove", 30.0, 5)
    )


def test_panel_loads_saved_settings(qtbot, project):
    project.set_annotation_settings(AnnotationSettings(tail_chain=False, filters=FilterSettings(likelihood_cutoff=None)))
    panel = FilterPanel(project)
    qtbot.addWidget(panel)
    assert (
        panel.tail_chain_box.isChecked(),
        panel.cutoff_box.isChecked(),
        panel.cutoff_spin.value(),
        panel.cutoff_spin.isEnabled(),
    ) == (False, False, 0.60, False)


def test_settings_changed_emitted(qtbot, project):
    panel = FilterPanel(project)
    qtbot.addWidget(panel)
    received = []
    panel.settingsChanged.connect(received.append)
    panel.tail_chain_box.setChecked(False)
    assert [s.tail_chain for s in received] == [False]


def test_demo_uses_tail_chain_setting(demo):
    workspace, fake = demo
    workspace.filter_panel.tail_chain_box.setChecked(False)
    workspace.demo_panel.demo_button.click()
    assert fake.calls[-1][1] is False  # return_scoremaps


def test_filter_change_clears_overlay(demo):
    workspace, _ = demo
    workspace.demo_panel.demo_button.click()
    assert workspace.demo_panel.overlay.visible  # precondition: the demo is shown
    workspace.filter_panel.cutoff_spin.setValue(0.7)
    assert not workspace.demo_panel.overlay.visible


def _dots(panel):
    return [i for i in panel.overlay.items if i.data(Qt.ItemDataRole.UserRole) in KEYPOINTS]


def test_flagged_points_marked_not_hidden(demo):
    workspace, _ = demo
    workspace.demo_panel.demo_button.click()
    dots = _dots(workspace.demo_panel)
    assert len(dots) == 12
    assert all(d.data(FLAG_ROLE) is True for d in dots)
    assert all(d.pen().style() == Qt.PenStyle.DashLine for d in dots)
    assert all(d.brush().color() == QColor(*KEYPOINT_COLORS[d.data(Qt.ItemDataRole.UserRole)]) for d in dots)


def test_unflagged_points_plain(demo):
    workspace, _ = demo
    workspace.filter_panel.cutoff_box.setChecked(False)
    workspace.demo_panel.demo_button.click()
    dots = _dots(workspace.demo_panel)
    assert len(dots) == 12
    assert all(d.data(FLAG_ROLE) is False for d in dots)


def test_removed_points_not_drawn(demo):
    workspace, _ = demo
    panel = workspace.filter_panel
    panel.action_box.setCurrentIndex(panel.action_box.findText("Remove"))
    workspace.demo_panel.demo_button.click()
    assert len(_dots(workspace.demo_panel)) == 0
    assert "12 flagged" in workspace.demo_panel.status_label.text()  # removed points still count as flagged


def test_status_reports_flagged(demo):
    workspace, _ = demo
    workspace.demo_panel.demo_button.click()
    assert "12 flagged" in workspace.demo_panel.status_label.text()


def test_speed_limit_demo_predicts_window(demo):
    workspace, fake = demo
    workspace.filter_panel.speed_box.setChecked(True)
    workspace.player.seek(12)
    workspace.demo_panel.demo_button.click()
    assert sum(len(frames) for frames, _, _ in fake.calls) == 25


def test_finetune_has_no_filter_panel(qtbot, tmp_path, project):
    window = MainWindow(project, library=_library(tmp_path))
    qtbot.addWidget(window)
    assert window.finetune_workspace.filter_panel is None
    assert isinstance(window.annotate_workspace.filter_panel, FilterPanel)
