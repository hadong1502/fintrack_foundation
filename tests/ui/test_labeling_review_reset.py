"""Spec-review fix I2 (#1, controller ruling): an approved frame edited in the labeling window needs review again
("relabel"); approved frames the window did not change stay approved. Every save path of the window counts: Ctrl+S
(save), moving to another video, and closing."""

from __future__ import annotations

import numpy as np
from synthetic import write_avi

from fintrack.core import KEYPOINTS, Pose, Project
from fintrack.ui import LabelingWindow, ReviewGrid


def _pose(value: float) -> Pose:
    return Pose(xy=np.full((len(KEYPOINTS), 2), value))


def _project(tmp_path):
    project = Project.create(tmp_path / "proj")
    a, b = project.add_videos([write_avi(tmp_path / "a.avi", n=20), write_avi(tmp_path / "b.avi", n=20)])
    project.save_labels(a, {3: _pose(5.0), 5: _pose(5.0)})
    project.save_labels(b, {4: _pose(5.0)})
    for vid, frame in ((a, 3), (a, 5), (b, 4)):
        project.set_review_decision(vid, frame, "approved")
    return project, a, b


def test_saving_an_edit_of_an_approved_frame_sets_relabel(qtbot, tmp_path):
    project, a, b = _project(tmp_path)
    window = LabelingWindow(project, [(a, 3), (a, 5)])
    qtbot.addWidget(window)
    window._set_point("eye_left", 10.0, 10.0)
    assert window.save()
    assert project.review_decisions() == {(a, 3): "relabel", (a, 5): "approved", (b, 4): "approved"}


def test_closing_the_window_after_an_edit_sets_relabel(qtbot, tmp_path):
    project, a, b = _project(tmp_path)
    window = LabelingWindow(project, [(a, 3), (a, 5)])
    qtbot.addWidget(window)
    window.show()
    window.go_to(1)
    window._set_point("eye_left", 10.0, 10.0)
    window.close()
    assert project.review_decisions() == {(a, 3): "approved", (a, 5): "relabel", (b, 4): "approved"}


def test_moving_to_another_video_saves_and_sets_relabel(qtbot, tmp_path):
    project, a, b = _project(tmp_path)
    window = LabelingWindow(project, [(a, 3), (b, 4)])
    qtbot.addWidget(window)
    window._set_point("eye_left", 10.0, 10.0)
    window.go_to(1)  # leaving video a saves it
    assert project.review_decisions()[(a, 3)] == "relabel"


def test_accepting_an_approved_frame_unchanged_keeps_it_approved(qtbot, tmp_path):
    project, a, b = _project(tmp_path)
    window = LabelingWindow(project, [(a, 3), (a, 5)])
    qtbot.addWidget(window)
    window.accept_frame()  # marks frame 3 edited, pose unchanged
    window.go_to(1)
    window._set_point("eye_left", 10.0, 10.0)
    assert window.save()
    assert project.review_decisions() == {(a, 3): "approved", (a, 5): "relabel", (b, 4): "approved"}


def test_grid_approve_after_relabel_is_saved(qtbot, tmp_path):
    """Grid reopens approved frame 3 (tile shows relabel), the edit is saved (disk: relabel), then the user approves
    it again in the grid: Save must write "approved"."""
    project, a, _b = _project(tmp_path)
    grid = ReviewGrid(project)
    qtbot.addWidget(grid)
    grid.show()
    grid.set_current(0)
    grid.reopen()
    window = grid.labeling_window
    qtbot.addWidget(window)
    window._set_point("eye_left", 10.0, 10.0)
    window.close()
    assert project.review_decisions()[(a, 3)] == "relabel"
    qtbot.waitUntil(lambda: grid._saved.get((a, 3)) == "relabel")  # the grid has refreshed after the close
    grid.decide("approved")
    assert grid.save()
    assert project.review_decisions()[(a, 3)] == "approved"
