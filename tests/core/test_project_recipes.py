"""Acceptance tests for recipes and cached backgrounds in the project (ticket #4; #1 user stories 19-21, 24-26)."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
from synthetic import write_avi, write_avi_frames

from fintrack.core import PROJECT_FILE, AdjustmentRecipe, Project, VideoError

RECIPE = AdjustmentRecipe(contrast=1.5, crop=(1, 2, 30, 20))


def _project(tmp_path, names=("a", "b")):
    project = Project.create(tmp_path / "proj")
    ids = project.add_videos([write_avi(tmp_path / f"{n}.avi") for n in names])
    return project, ids


def _uniform_video(path, value, n=5):
    return write_avi_frames(path, [np.full((48, 64), value, np.uint8)] * n)


def test_recipe_default_is_identity(tmp_path):
    project, (a, _) = _project(tmp_path)
    assert project.recipe(a) == AdjustmentRecipe()


def test_recipe_unknown_id_raises_key_error(tmp_path):
    project, _ = _project(tmp_path)
    with pytest.raises(KeyError):
        project.recipe("nope")


def test_set_recipe_on_several_videos(tmp_path):
    project, (a, b) = _project(tmp_path)
    project.set_recipe([a, b], RECIPE)
    assert (project.recipe(a), project.recipe(b)) == (RECIPE, RECIPE)


def test_recipes_restored_on_reopen(tmp_path):
    project, (a, _) = _project(tmp_path)
    project.set_recipe([a], RECIPE)
    assert Project.open(project.folder).recipe(a) == RECIPE


def test_set_recipe_unknown_id_raises_key_error(tmp_path):
    project, (a, _) = _project(tmp_path)
    with pytest.raises(KeyError):
        project.set_recipe([a, "nope"], RECIPE)


def test_set_recipe_unknown_id_changes_nothing(tmp_path):
    project, (a, _) = _project(tmp_path)
    try:
        project.set_recipe([a, "nope"], RECIPE)
    except KeyError:
        pass  # the raise itself is pinned by the test above; here the stub's NotImplementedError must fail us
    assert project.recipe(a) == AdjustmentRecipe()


def test_background_cached_in_project_folder(tmp_path):
    project, (a, _) = _project(tmp_path)
    project.background(a)
    assert (project.folder / "backgrounds" / f"{a}.npy").exists()


def test_background_used_from_cache_when_video_missing(tmp_path):
    project, (a, _) = _project(tmp_path)
    first = project.background(a)
    os.replace(tmp_path / "a.avi", tmp_path / "moved.avi")
    reopened = Project.open(project.folder)
    assert np.array_equal(reopened.background(a), first)


def test_background_recomputed_after_relocate(tmp_path):
    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([_uniform_video(tmp_path / "one.avi", 200)])
    project.background(vid)
    project.relink_video(vid, _uniform_video(tmp_path / "two.avi", 100))
    assert np.all(project.background(vid) == 100)


def test_background_missing_video_and_no_cache_raises_video_error(tmp_path):
    project, (a, _) = _project(tmp_path)
    os.replace(tmp_path / "a.avi", tmp_path / "moved.avi")
    with pytest.raises(VideoError):
        Project.open(project.folder).background(a)


def test_remove_video_drops_recipe(tmp_path):
    project, (a, _) = _project(tmp_path)
    project.set_recipe([a], RECIPE)
    project.remove_video(a)
    data = json.loads((project.folder / PROJECT_FILE).read_text(encoding="utf-8"))
    assert a not in data.get("recipes", {})
