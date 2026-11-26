"""Spec-review fix (#1, story 39): the Fine-tune tab's Auto-adjust works like the Annotate tab's. It uses the library's
default model through the Fine-tune tab's shared predictor cache (the frame selection panel's), previews the
suggestion and saves it on Accept; no demo panel is added to the Fine-tune tab."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from fakes import FakePredictor
from synthetic import write_avi_frames
from test_auto_adjust_panel import _library, _poses

from fintrack.core import AdjustmentRecipe, ModelLibrary, Project, auto_adjust
from fintrack.ui import MainWindow

CURRENT = AdjustmentRecipe(crop=(2, 2, 30, 30), clahe=2.0)


def _window(qtbot, tmp_path, library):
    project = Project.create(tmp_path / "proj")
    video = write_avi_frames(tmp_path / "a.avi", [np.full((48, 64), 100, np.uint8)] * 12)
    (vid,) = project.add_videos([video])
    project.set_recipe([vid], CURRENT)
    window = MainWindow(project, library=library)
    qtbot.addWidget(window)
    ws = window.finetune_workspace
    loads = []
    ws.selection_panel.predictor_factory = lambda info, device: loads.append(info.name) or FakePredictor(_poses)
    ws.videos.set_current(vid)
    return window, ws, project, vid, loads


def _expected(ws):
    return auto_adjust(ws.current_source(), FakePredictor(_poses), seed=0, base=CURRENT)


def test_finetune_auto_button_is_enabled_with_a_video_and_a_default_model(qtbot, tmp_path):
    _w, ws, *_ = _window(qtbot, tmp_path, _library(tmp_path))
    assert ws.recipe_panel.auto_button.isEnabled()
    assert ws.demo_panel is None


def test_finetune_auto_button_is_disabled_without_a_model(qtbot, tmp_path):
    _w, ws, *_ = _window(qtbot, tmp_path, ModelLibrary(tmp_path / "empty"))
    assert not ws.recipe_panel.auto_button.isEnabled()


def test_finetune_auto_button_is_disabled_without_a_video(qtbot, tmp_path):
    _w, ws, *_ = _window(qtbot, tmp_path, _library(tmp_path))
    ws.videos.set_current(None)
    assert not ws.recipe_panel.auto_button.isEnabled()


def test_finetune_auto_previews_and_accept_saves(qtbot, tmp_path):
    _w, ws, project, vid, loads = _window(qtbot, tmp_path, _library(tmp_path))
    rp = ws.recipe_panel
    rp.auto_button.click()
    assert rp.auto_accept_button.isEnabled() and project.recipe(vid) == CURRENT  # previewed, not saved yet
    rp.auto_accept_button.click()
    expected = _expected(ws)
    assert project.recipe(vid) == expected
    assert expected == replace(CURRENT, brightness=expected.brightness, contrast=expected.contrast,
                               gamma=expected.gamma)
    assert loads == ["m1"]  # the library's default model


def test_finetune_auto_cancel_keeps_the_recipe(qtbot, tmp_path):
    _w, ws, project, vid, _loads = _window(qtbot, tmp_path, _library(tmp_path))
    ws.recipe_panel.auto_button.click()
    assert ws.recipe_panel.auto_cancel_button.isEnabled()  # a suggestion is previewed
    ws.recipe_panel.auto_cancel_button.click()
    assert project.recipe(vid) == CURRENT and ws.recipe_panel.recipe() == CURRENT


def test_finetune_auto_shares_the_predictor_with_labeling_and_auto_select(qtbot, tmp_path):
    _w, ws, _project, _vid, loads = _window(qtbot, tmp_path, _library(tmp_path))
    ws.recipe_panel.auto_button.click()
    ws.recipe_panel.auto_cancel_button.click()
    ws.recipe_panel.auto_button.click()
    assert ws.recipe_panel.auto_accept_button.isEnabled()
    ws.recipe_panel.auto_cancel_button.click()
    ws.selection_panel.run_auto_select()
    assert loads == ["m1"]


def test_finetune_auto_model_failure_is_shown_and_keeps_the_recipe(qtbot, tmp_path):
    _w, ws, project, vid, _loads = _window(qtbot, tmp_path, _library(tmp_path))

    def broken(info, device):
        raise RuntimeError("weights unreadable")

    ws.selection_panel.predictor_factory = broken
    ws.recipe_panel.auto_button.click()  # must not raise out of the slot
    assert "weights unreadable" in ws.selection_panel.status_label.text()
    assert project.recipe(vid) == CURRENT and ws.recipe_panel.auto_button.isEnabled()
