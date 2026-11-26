"""Acceptance tests for the recipe panel and live preview (ticket #4; #1 user stories 19-21, 24-26).

Synthetic videos: write_avi frames are uniform grey 10*i (64x48); pixel values read back from the displayed pixmap
go through lossless FFV1 with 3 channels, so they are compared with abs=1 (decode rounding, as in #3's tests).
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from synthetic import write_avi, write_avi_frames

from fintrack.core import AdjustmentRecipe, Project
from fintrack.ui.recipe_panel import RecipePanel
from fintrack.ui.workspace import VideoWorkspace


def _project(tmp_path, names=("a", "b")):
    project = Project.create(tmp_path / "proj")
    ids = project.add_videos([write_avi(tmp_path / f"{n}.avi") for n in names])
    return project, ids


def _panel(qtbot, project):
    panel = RecipePanel(project)
    qtbot.addWidget(panel)
    return panel


def _workspace(qtbot, project, select=None):
    # The widget closes (and closes its VideoSource) at teardown via qtbot.addWidget -> closeEvent.
    widget = VideoWorkspace(project)
    qtbot.addWidget(widget)
    if select is not None:
        widget.videos.set_current(select)
    return widget


def _pixel(workspace, x, y):
    return workspace.player.view.frame_item.pixmap().toImage().pixelColor(x, y).red()


def _moving_block_video(path, n=20):
    frames = []
    for k in range(n):
        f = np.full((48, 64), 200, np.uint8)
        r, c = 8 * (k // 16), 4 * (k % 16)
        f[r:r + 4, c:c + 4] = 20
        frames.append(f)
    return write_avi_frames(path, frames)


def test_panel_loads_video_recipe(qtbot, tmp_path):
    project, (a, _) = _project(tmp_path)
    project.set_recipe([a], AdjustmentRecipe(contrast=2.0))
    panel = _panel(qtbot, project)
    panel.set_video(a)
    assert panel.contrast_slider.value() == 200


def test_slider_change_saves_recipe(qtbot, tmp_path):
    project, (a, _) = _project(tmp_path)
    panel = _panel(qtbot, project)
    panel.set_video(a)
    panel.brightness_slider.setValue(30)
    assert project.recipe(a).brightness == 30


def test_slider_change_is_persisted_to_disk(qtbot, tmp_path):
    project, (a, _) = _project(tmp_path)
    panel = _panel(qtbot, project)
    panel.set_video(a)
    panel.brightness_slider.setValue(30)
    assert Project.open(project.folder).recipe(a).brightness == 30


def test_slider_change_emits_recipe_changed(qtbot, tmp_path):
    project, (a, _) = _project(tmp_path)
    panel = _panel(qtbot, project)
    panel.set_video(a)
    with qtbot.waitSignal(panel.recipeChanged, timeout=1000) as blocker:
        panel.gamma_slider.setValue(200)
    assert blocker.args[0].gamma == 2.0


def test_no_video_disables_controls(qtbot, tmp_path):
    project, (a, _) = _project(tmp_path)
    panel = _panel(qtbot, project)
    panel.set_video(a)
    panel.set_video(None)
    assert not panel.brightness_slider.isEnabled()


def test_apply_to_ticked_sets_same_recipe(qtbot, tmp_path):
    project, (a, b) = _project(tmp_path)
    ws = _workspace(qtbot, project, select=a)
    ws.recipe_panel.contrast_slider.setValue(150)
    ws.videos.set_ticked([a, b])
    ws.recipe_panel.apply_ticked_button.click()
    assert project.recipe(b).contrast == 1.5


def test_preview_updates_live(qtbot, tmp_path):
    project, (a, _) = _project(tmp_path)
    ws = _workspace(qtbot, project, select=a)
    ws.player.seek(2)
    ws.recipe_panel.invert_box.setChecked(True)
    assert _pixel(ws, 32, 24) == pytest.approx(235, abs=1)  # 255 - 20


def test_crop_changes_preview_size(qtbot, tmp_path):
    project, (a, _) = _project(tmp_path)
    ws = _workspace(qtbot, project, select=a)
    panel = ws.recipe_panel
    panel.crop_x.setValue(0)
    panel.crop_y.setValue(0)
    panel.crop_w.setValue(32)
    panel.crop_h.setValue(24)
    panel.crop_box.setChecked(True)
    size = ws.player.view.frame_item.pixmap().size()
    assert (size.width(), size.height()) == (32, 24)


def test_preview_writes_no_files(qtbot, tmp_path):
    project, (a, _) = _project(tmp_path)
    ws = _workspace(qtbot, project, select=a)
    panel = ws.recipe_panel
    panel.brightness_slider.setValue(20)
    panel.contrast_slider.setValue(150)
    panel.gamma_slider.setValue(150)
    panel.clahe_slider.setValue(20)
    panel.invert_box.setChecked(True)
    for i in (1, 3, 5):
        ws.player.seek(i)
    assert os.listdir(project.folder) == ["fintrack_project.json"]


def test_motion_view_in_preview(qtbot, tmp_path):
    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([_moving_block_video(tmp_path / "blocks.avi")])
    ws = _workspace(qtbot, project, select=vid)
    ws.recipe_panel.motion_box.setChecked(True)
    ws.player.seek(0)
    assert _pixel(ws, 1, 1) == pytest.approx(180, abs=1)  # inside frame 0's block: |20 - 200|


def test_motion_view_in_preview_background_is_black(qtbot, tmp_path):
    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([_moving_block_video(tmp_path / "blocks.avi")])
    ws = _workspace(qtbot, project, select=vid)
    ws.recipe_panel.motion_box.setChecked(True)
    ws.player.seek(0)
    assert _pixel(ws, 40, 40) == pytest.approx(0, abs=1)  # outside every block: |200 - 200|
