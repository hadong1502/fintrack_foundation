"""Acceptance tests for the Auto button: preview, accept, cancel (ticket #8; #1 user stories 22-23).

New widget names pinned here (not in the interface catalogue, chosen by this ticket): `auto_button`,
`auto_accept_button`, `auto_cancel_button` on RecipePanel; DemoPanel (which owns the model picker and the
predictors) wires them, so a test builds `DemoPanel(workspace, library, predictor_factory=...)` as in
test_demo_panel.py and drives `workspace.recipe_panel`.

The video is constant grey 100, so the sampled frames do not matter and the expected best recipe is whatever
core auto_adjust returns for the same fake (ticket #8 core tests pin that function itself). Displayed pixels go
through lossless FFV1, compared with abs=1.
"""

from __future__ import annotations

import numpy as np
import pytest
from fakes import FakePredictor
from synthetic import write_avi_frames

from fintrack.core import (
    KEYPOINTS,
    AdjustmentRecipe,
    ModelLibrary,
    Pose,
    Project,
    apply_recipe,
    auto_adjust,
    write_model_package,
)
from fintrack.ui import DemoPanel
from fintrack.ui.workspace import VideoWorkspace

PREVIOUS = AdjustmentRecipe(contrast=2.0)


def _likelihood(frame):
    return max(0.01, 1.0 - abs(float(frame.mean()) - 160.0) / 255.0)


def _poses(frame):
    return Pose(xy=np.zeros((len(KEYPOINTS), 2)), likelihood=np.full(len(KEYPOINTS), _likelihood(frame)))


def _library(tmp_path):
    lib = ModelLibrary(tmp_path / "lib")
    (tmp_path / "w.bin").write_bytes(b"weights")
    (tmp_path / "c.txt").write_bytes(b"method: dummy\n")
    pkg = tmp_path / "pkgs" / "m1"
    pkg.parent.mkdir(parents=True, exist_ok=True)
    write_model_package(pkg, name="m1", weights=tmp_path / "w.bin", config=tmp_path / "c.txt")
    lib.import_package(pkg)
    lib.set_default("m1")
    return lib


def _setup(qtbot, tmp_path, factory=None):
    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([write_avi_frames(tmp_path / "a.avi", [np.full((48, 64), 100, np.uint8)] * 12)])
    project.set_recipe([vid], PREVIOUS)
    workspace = VideoWorkspace(project)
    qtbot.addWidget(workspace)
    workspace.videos.set_current(vid)
    factory = factory or (lambda info, device: FakePredictor(_poses))
    panel = DemoPanel(workspace, _library(tmp_path), predictor_factory=factory)
    qtbot.addWidget(panel)
    return workspace, panel, project, vid


def _expected_best(workspace):
    return auto_adjust(workspace.current_source(), FakePredictor(_poses), seed=0)


def _pixel(workspace):
    return workspace.player.view.frame_item.pixmap().toImage().pixelColor(0, 0).red()


def test_auto_button_is_enabled_with_a_video_and_a_model(qtbot, tmp_path):
    workspace, *_ = _setup(qtbot, tmp_path)
    assert workspace.recipe_panel.auto_button.isEnabled()


def test_auto_button_is_disabled_without_a_selected_video(qtbot, tmp_path):
    workspace, *_ = _setup(qtbot, tmp_path)
    workspace.videos.set_current(None)
    assert not workspace.recipe_panel.auto_button.isEnabled()


def test_accept_and_cancel_are_disabled_before_auto_runs(qtbot, tmp_path):
    rp = _setup(qtbot, tmp_path)[0].recipe_panel
    assert not rp.auto_accept_button.isEnabled() and not rp.auto_cancel_button.isEnabled()


def test_auto_shows_the_best_recipe_in_the_panel(qtbot, tmp_path):
    workspace, *_ = _setup(qtbot, tmp_path)
    workspace.recipe_panel.auto_button.click()
    assert workspace.recipe_panel.recipe() == _expected_best(workspace)


def test_auto_previews_the_best_recipe_in_the_player(qtbot, tmp_path):
    workspace, *_ = _setup(qtbot, tmp_path)
    workspace.recipe_panel.auto_button.click()
    expected = int(apply_recipe(workspace.current_source().frame(0), _expected_best(workspace))[0, 0])
    assert _pixel(workspace) == pytest.approx(expected, abs=1)


def test_preview_waits_for_accept_or_cancel(qtbot, tmp_path):
    rp = _setup(qtbot, tmp_path)[0].recipe_panel
    rp.auto_button.click()
    assert rp.auto_accept_button.isEnabled() and rp.auto_cancel_button.isEnabled()


def test_accept_keeps_the_recipe_in_the_project(qtbot, tmp_path):
    workspace, _, project, vid = _setup(qtbot, tmp_path)
    workspace.recipe_panel.auto_button.click()
    workspace.recipe_panel.auto_accept_button.click()
    assert project.recipe(vid) == _expected_best(workspace)


def test_accept_ends_the_preview(qtbot, tmp_path):
    rp = _setup(qtbot, tmp_path)[0].recipe_panel
    rp.auto_button.click()
    rp.auto_accept_button.click()
    assert not rp.auto_accept_button.isEnabled() and not rp.auto_cancel_button.isEnabled()


def test_cancel_restores_the_previous_recipe_in_the_panel(qtbot, tmp_path):
    rp = _setup(qtbot, tmp_path)[0].recipe_panel
    rp.auto_button.click()
    rp.auto_cancel_button.click()
    assert rp.recipe() == PREVIOUS


def test_cancel_restores_the_previous_recipe_in_the_project(qtbot, tmp_path):
    workspace, _, project, vid = _setup(qtbot, tmp_path)
    workspace.recipe_panel.auto_button.click()
    workspace.recipe_panel.auto_cancel_button.click()
    assert project.recipe(vid) == PREVIOUS


def test_cancel_restores_the_previous_preview_in_the_player(qtbot, tmp_path):
    workspace, *_ = _setup(qtbot, tmp_path)
    workspace.recipe_panel.auto_button.click()
    workspace.recipe_panel.auto_cancel_button.click()
    expected = int(apply_recipe(workspace.current_source().frame(0), PREVIOUS)[0, 0])
    assert _pixel(workspace) == pytest.approx(expected, abs=1)


def test_cancel_ends_the_preview(qtbot, tmp_path):
    rp = _setup(qtbot, tmp_path)[0].recipe_panel
    rp.auto_button.click()
    rp.auto_cancel_button.click()
    assert not rp.auto_accept_button.isEnabled() and not rp.auto_cancel_button.isEnabled()


def test_auto_button_is_disabled_while_auto_adjust_runs(qtbot, tmp_path):
    """Observable responsiveness: the button cannot be clicked again mid-run (re-entrancy)."""
    seen = []
    holder = {}

    def poses(frame):
        seen.append(holder["rp"].auto_button.isEnabled())
        return _poses(frame)

    workspace, *_ = _setup(qtbot, tmp_path, factory=lambda info, device: FakePredictor(poses))
    holder["rp"] = workspace.recipe_panel
    workspace.recipe_panel.auto_button.click()
    assert seen and not any(seen)


def test_auto_button_is_usable_again_after_the_run(qtbot, tmp_path):
    rp = _setup(qtbot, tmp_path)[0].recipe_panel
    rp.auto_button.click()
    assert rp.auto_button.isEnabled()


def test_the_ui_processes_events_during_the_run(qtbot, tmp_path):
    """Responsive UI: a queued timer fires while the predictor is still being called, not only after the run."""
    from PySide6.QtCore import QTimer

    fired, fired_during = [], []
    state = {"done": False}

    def poses(frame):
        if not fired:
            QTimer.singleShot(0, lambda: fired.append(True))
        fired_during.append(bool(fired) and not state["done"])
        return _poses(frame)

    workspace, *_ = _setup(qtbot, tmp_path, factory=lambda info, device: FakePredictor(poses))
    workspace.recipe_panel.auto_button.click()
    state["done"] = True
    assert any(fired_during)


def test_a_predictor_failure_keeps_the_current_recipe(qtbot, tmp_path):
    def boom(frame):
        raise RuntimeError("model exploded")

    workspace, _, project, vid = _setup(qtbot, tmp_path, factory=lambda info, device: FakePredictor(boom))
    workspace.recipe_panel.auto_button.click()  # must not raise out of the slot
    assert project.recipe(vid) == PREVIOUS and workspace.recipe_panel.auto_button.isEnabled()
