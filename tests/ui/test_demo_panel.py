"""Acceptance tests for the demo overlay on the Annotate tab (ticket #6; #1 user stories 28-30, 38, 49, 64).

Synthetic video: write_avi frames are 64x48. FakePredictor stands in for the model (no weights needed).
Pose coordinates are compared with abs=1e-6: they are exact floats set by the test, only Qt's float geometry
is in between.
"""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import Qt
from synthetic import write_avi
from fakes import FakePredictor

from fintrack.core import (
    KEYPOINTS,
    SKELETON,
    AdjustmentRecipe,
    ModelError,
    ModelLibrary,
    Pose,
    Project,
    write_model_package,
)
from fintrack.ui import DemoPanel, MainWindow
from fintrack.ui.workspace import VideoWorkspace


def _library(tmp_path, *names):
    lib = ModelLibrary(tmp_path / "lib")
    for name in names:
        src = tmp_path / f"src_{name}"
        src.mkdir(parents=True, exist_ok=True)
        (src / "weights.bin").write_bytes(b"weights")
        (src / "config.txt").write_bytes(b"method: dummy\n")
        pkg = tmp_path / "pkgs" / name
        pkg.parent.mkdir(parents=True, exist_ok=True)
        write_model_package(pkg, name=name, weights=src / "weights.bin", config=src / "config.txt")
        lib.import_package(pkg)
    if names:
        lib.set_default(names[0])
    return lib


def _project(tmp_path, with_video=True):
    project = Project.create(tmp_path / "proj")
    ids = project.add_videos([write_avi(tmp_path / "a.avi")]) if with_video else []
    return project, (ids[0] if ids else None)


def _setup(qtbot, tmp_path, *, models=("m1",), select=True, factory=None, recipe=None):
    project, vid = _project(tmp_path)
    if recipe is not None:
        project.set_recipe([vid], recipe)
    lib = _library(tmp_path, *models)
    workspace = VideoWorkspace(project)
    qtbot.addWidget(workspace)
    if select:
        workspace.videos.set_current(vid)
    calls = []

    def default_factory(info, device):
        calls.append((info.name, device))
        return FakePredictor()

    panel = DemoPanel(workspace, lib, predictor_factory=factory or default_factory)
    qtbot.addWidget(panel)
    return workspace, panel, calls, project


def _dots(panel):
    return [i for i in panel.overlay.items if i.data(Qt.ItemDataRole.UserRole) in KEYPOINTS]


def test_skeleton_has_11_edges_over_known_keypoints():
    assert len(SKELETON) == 11
    assert all(a in KEYPOINTS and b in KEYPOINTS for a, b in SKELETON)


def test_demo_shows_overlay(qtbot, tmp_path):
    _, panel, _, _ = _setup(qtbot, tmp_path)
    panel.demo_button.click()
    assert panel.overlay.visible


def test_demo_draws_12_dots(qtbot, tmp_path):
    _, panel, _, _ = _setup(qtbot, tmp_path)
    panel.demo_button.click()
    assert len(_dots(panel)) == 12


def test_second_click_clears(qtbot, tmp_path):
    _, panel, _, _ = _setup(qtbot, tmp_path)
    panel.demo_button.click()
    panel.demo_button.click()
    assert not panel.overlay.visible


def test_frame_change_clears(qtbot, tmp_path):
    workspace, panel, _, _ = _setup(qtbot, tmp_path)
    panel.demo_button.click()
    workspace.player.seek(5)
    assert not panel.overlay.visible


def test_recipe_change_clears(qtbot, tmp_path):
    workspace, panel, _, _ = _setup(qtbot, tmp_path)
    panel.demo_button.click()
    workspace.recipe_panel.brightness_slider.setValue(20)
    assert not panel.overlay.visible


def test_overlay_dot_colours(qtbot, tmp_path):
    _, panel, _, _ = _setup(qtbot, tmp_path)
    panel.demo_button.click()
    dot = next(d for d in _dots(panel) if d.data(Qt.ItemDataRole.UserRole) == "eye_left")
    assert dot.brush().color().getRgb()[:3] == (255, 0, 255)


def test_overlay_drawn_in_displayed_crop_coordinates(qtbot, tmp_path):
    # Pose is in original pixels (crop origin (10, 20) included); the player shows the cropped frame, so the
    # dot must sit at pose xy - (10, 20) = (5, 7).
    def factory(info, device):
        pose = Pose(xy=np.tile([15.0, 27.0], (len(KEYPOINTS), 1)), likelihood=np.full(len(KEYPOINTS), 0.5))
        return FakePredictor(poses=lambda frame: pose)

    _, panel, _, _ = _setup(qtbot, tmp_path, factory=factory, recipe=AdjustmentRecipe(crop=(10, 20, 30, 20)))
    panel.demo_button.click()
    centre = next(d for d in _dots(panel) if d.data(Qt.ItemDataRole.UserRole) == "eye_left").sceneBoundingRect().center()
    assert (centre.x(), centre.y()) == pytest.approx((5.0, 7.0), abs=1e-6)


def test_demo_disabled_without_model(qtbot, tmp_path):
    _, panel, _, _ = _setup(qtbot, tmp_path, models=())
    assert not panel.demo_button.isEnabled()


def test_demo_without_model_points_to_models_tab(qtbot, tmp_path):
    _, panel, _, _ = _setup(qtbot, tmp_path, models=())
    assert "Models tab" in panel.status_label.text()


def test_demo_disabled_without_video(qtbot, tmp_path):
    project, _ = _project(tmp_path, with_video=False)
    workspace = VideoWorkspace(project)
    qtbot.addWidget(workspace)
    panel = DemoPanel(workspace, _library(tmp_path, "m1"), predictor_factory=lambda i, d: FakePredictor())
    qtbot.addWidget(panel)
    assert not panel.demo_button.isEnabled()


def test_model_load_error_shown_not_raised(qtbot, tmp_path):
    def factory(info, device):
        raise ModelError("boom")

    _, panel, _, _ = _setup(qtbot, tmp_path, factory=factory)
    panel.demo_button.click()
    assert "boom" in panel.status_label.text()


def test_model_load_error_leaves_overlay_hidden(qtbot, tmp_path):
    def factory(info, device):
        raise ModelError("boom")

    _, panel, _, _ = _setup(qtbot, tmp_path, factory=factory)
    panel.demo_button.click()
    assert not panel.overlay.visible


def test_predictor_reused_between_demos(qtbot, tmp_path):
    _, panel, calls, _ = _setup(qtbot, tmp_path)
    panel.demo_button.click()
    panel.demo_button.click()  # clears
    panel.demo_button.click()
    assert len(calls) == 1


def test_demo_writes_no_files(qtbot, tmp_path):
    _, panel, _, project = _setup(qtbot, tmp_path)
    root = tmp_path / "proj"
    before = sorted((p.relative_to(root), p.stat().st_size) for p in root.rglob("*"))
    panel.demo_button.click()
    after = sorted((p.relative_to(root), p.stat().st_size) for p in root.rglob("*"))
    assert after == before


def test_main_window_annotate_has_demo_panel(qtbot, tmp_path):
    project, _ = _project(tmp_path)
    window = MainWindow(project, library=_library(tmp_path, "m1"))
    qtbot.addWidget(window)
    assert isinstance(window.annotate_workspace.demo_panel, DemoPanel)


def test_main_window_finetune_has_no_demo_panel(qtbot, tmp_path):
    project, _ = _project(tmp_path)
    window = MainWindow(project, library=_library(tmp_path, "m1"))
    qtbot.addWidget(window)
    assert window.finetune_workspace.demo_panel is None
