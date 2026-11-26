"""Spec-review fix I1 (#1): the Annotate and Fine-tune tabs each have a recipe panel for the same video; a change in
one must not revert what the other saved. A control change writes only the changed field onto the project's current
recipe, and a panel shows the project's recipe again when its tab becomes visible."""

from __future__ import annotations

import pytest
from synthetic import write_avi

from fintrack.core import AdjustmentRecipe, Project
from fintrack.ui import MainWindow


@pytest.fixture
def window(qtbot, tmp_path):
    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([write_avi(tmp_path / "fish.avi", n=10)])
    window = MainWindow(project)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)
    for ws in (window.annotate_workspace, window.finetune_workspace):
        ws.videos.set_current(vid)
    return window, project, vid


def test_brightness_on_annotate_and_gamma_on_finetune_are_both_kept(window):
    """The reviewer's scenario, in the real MainWindow."""
    w, project, vid = window
    w.tabs.setCurrentIndex(0)
    w.annotate_workspace.recipe_panel.brightness_slider.setValue(40)
    w.tabs.setCurrentIndex(1)
    w.finetune_workspace.recipe_panel.gamma_slider.setValue(150)
    recipe = project.recipe(vid)
    assert (recipe.brightness, recipe.gamma) == (40.0, 1.5)


def test_a_change_keeps_fields_saved_from_the_other_tab_even_without_a_tab_switch(window):
    w, project, vid = window
    w.annotate_workspace.recipe_panel.brightness_slider.setValue(40)
    w.finetune_workspace.recipe_panel.crop_box.setChecked(True)
    recipe = project.recipe(vid)
    assert recipe.brightness == 40.0 and recipe.crop is not None


def test_a_panel_shows_the_other_tabs_change_when_its_tab_is_shown(window):
    w, project, vid = window
    w.tabs.setCurrentIndex(0)
    w.annotate_workspace.recipe_panel.brightness_slider.setValue(40)
    w.tabs.setCurrentIndex(1)
    w.finetune_workspace.recipe_panel.gamma_slider.setValue(150)
    w.tabs.setCurrentIndex(0)
    assert w.annotate_workspace.recipe_panel.recipe() == AdjustmentRecipe(brightness=40.0, gamma=1.5)


def test_the_player_follows_the_reloaded_recipe(window):
    w, project, vid = window
    w.tabs.setCurrentIndex(1)
    project.set_recipe([vid], AdjustmentRecipe(invert=True))  # saved elsewhere (another tab)
    seen = []
    w.annotate_workspace.recipe_panel.recipeChanged.connect(seen.append)
    w.tabs.setCurrentIndex(0)
    assert seen and seen[-1] == AdjustmentRecipe(invert=True)
