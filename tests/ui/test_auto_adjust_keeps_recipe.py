"""Spec-review fix (#1, stories 22/25) in the UI: Auto-adjust on a video with a crop and CLAHE previews and saves a
recipe that keeps them; Crop stays ticked after Accept."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from fakes import FakePredictor
from synthetic import write_avi_frames
from test_auto_adjust_panel import _library, _poses

from fintrack.core import AdjustmentRecipe, Project
from fintrack.core.autoadjust import AUTO_GRID
from fintrack.ui import DemoPanel
from fintrack.ui.workspace import VideoWorkspace

CURRENT = AdjustmentRecipe(crop=(2, 2, 30, 30), clahe=2.0)


def _setup(qtbot, tmp_path, recipe=CURRENT):
    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([write_avi_frames(tmp_path / "a.avi", [np.full((48, 64), 100, np.uint8)] * 12)])
    project.set_recipe([vid], recipe)
    workspace = VideoWorkspace(project)
    qtbot.addWidget(workspace)
    workspace.videos.set_current(vid)
    panel = DemoPanel(workspace, _library(tmp_path), predictor_factory=lambda info, device: FakePredictor(_poses))
    qtbot.addWidget(panel)
    return workspace, project, vid


def _bcg(recipe):
    return (recipe.brightness, recipe.contrast, recipe.gamma)


def test_crop_and_clahe_survive_accept(qtbot, tmp_path):
    workspace, project, vid = _setup(qtbot, tmp_path)
    rp = workspace.recipe_panel
    rp.auto_button.click()
    assert rp.crop_box.isChecked()  # the preview keeps the crop
    rp.auto_accept_button.click()
    saved = project.recipe(vid)
    assert (saved.crop, saved.clahe) == ((2, 2, 30, 30), 2.0)
    assert saved == replace(CURRENT, brightness=saved.brightness, contrast=saved.contrast, gamma=saved.gamma)
    assert _bcg(saved) in {_bcg(g) for g in AUTO_GRID}
    assert rp.crop_box.isChecked() and rp.recipe() == saved


def test_motion_view_survives_accept(qtbot, tmp_path):
    workspace, project, vid = _setup(qtbot, tmp_path, AdjustmentRecipe(motion_view=True, invert=True))
    rp = workspace.recipe_panel
    rp.auto_button.click()
    rp.auto_accept_button.click()
    saved = project.recipe(vid)
    assert saved.motion_view and saved.invert
