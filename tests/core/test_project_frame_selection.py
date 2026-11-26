"""Acceptance tests for frame selections in the project (ticket #9; #1 user stories 40, 43)."""

from __future__ import annotations

import pytest
from synthetic import write_avi

from fintrack.core import Project


def _project(tmp_path, names=("a", "b")):
    project = Project.create(tmp_path / "proj")
    ids = project.add_videos([write_avi(tmp_path / f"{n}.avi") for n in names])
    return project, ids


def test_selection_is_empty_by_default(tmp_path):
    project, (a, _) = _project(tmp_path)
    assert project.frame_selection(a) == []


def test_set_selection_is_returned_sorted_and_unique(tmp_path):
    project, (a, _) = _project(tmp_path)
    project.set_frame_selection(a, [5, 3, 5, 1])
    assert project.frame_selection(a) == [1, 3, 5]


def test_set_selection_replaces_the_previous_one(tmp_path):
    project, (a, _) = _project(tmp_path)
    project.set_frame_selection(a, [1, 2])
    project.set_frame_selection(a, [7])
    assert project.frame_selection(a) == [7]


def test_selections_are_per_video(tmp_path):
    project, (a, b) = _project(tmp_path)
    project.set_frame_selection(a, [4])
    assert (project.frame_selection(a), project.frame_selection(b)) == ([4], [])


def test_selection_accepts_any_iterable(tmp_path):
    project, (a, _) = _project(tmp_path)
    project.set_frame_selection(a, (f for f in (9, 2)))
    assert project.frame_selection(a) == [2, 9]


def test_selection_returns_python_ints(tmp_path):
    project, (a, _) = _project(tmp_path)
    project.set_frame_selection(a, [3])
    assert all(type(f) is int for f in project.frame_selection(a))


def test_returned_list_is_a_copy(tmp_path):
    project, (a, _) = _project(tmp_path)
    project.set_frame_selection(a, [3])
    project.frame_selection(a).append(99)
    assert project.frame_selection(a) == [3]


def test_selection_restored_on_reopen_after_save(tmp_path):
    project, (a, b) = _project(tmp_path)
    project.set_frame_selection(a, [8, 2, 14])
    project.save()
    reopened = Project.open(project.folder)
    assert (reopened.frame_selection(a), reopened.frame_selection(b)) == ([2, 8, 14], [])


def test_removing_all_frames_is_saved(tmp_path):
    project, (a, _) = _project(tmp_path)
    project.set_frame_selection(a, [1, 2])
    project.save()
    project.set_frame_selection(a, [])
    project.save()
    assert Project.open(project.folder).frame_selection(a) == []


def test_frame_selection_unknown_id_raises_key_error(tmp_path):
    project, _ = _project(tmp_path)
    with pytest.raises(KeyError):
        project.frame_selection("nope")


def test_set_frame_selection_unknown_id_raises_key_error(tmp_path):
    project, _ = _project(tmp_path)
    with pytest.raises(KeyError):
        project.set_frame_selection("nope", [1])
