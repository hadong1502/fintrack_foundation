"""Spec-review fix C1 (#1): two labeling windows on the same video must not undo each other's saved labels.

A LabelingWindow writes only the frames it edited, on top of the labels on disk at save time; the review grid raises
its open labeling window instead of stacking a second one on the same frame.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QApplication
from synthetic import write_avi

from fintrack.core import KEYPOINTS, Pose, Project
from fintrack.ui import LabelingWindow, ReviewGrid


def _pose(value: float) -> Pose:
    return Pose(xy=np.full((len(KEYPOINTS), 2), value))


def _project(tmp_path):
    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([write_avi(tmp_path / "fish.avi", n=20)])
    project.save_labels(vid, {3: _pose(1.0), 5: _pose(1.0)})
    return project, vid


def _grid(qtbot, project):
    grid = ReviewGrid(project)
    qtbot.addWidget(grid)
    grid.show()
    return grid


def _open_windows(project):
    return [
        w for w in QApplication.topLevelWidgets()
        if isinstance(w, LabelingWindow) and w.isVisible() and w.project is project
    ]


def test_grid_reopen_of_two_frames_keeps_both_edits(qtbot, tmp_path):
    """The reviewer's scenario: reopen frame 3 and edit it, reopen frame 5 (while frame 3's window is still open),
    edit it, close everything -> frame 3 keeps its edit."""
    project, vid = _project(tmp_path)
    grid = _grid(qtbot, project)
    grid.set_current(0)
    grid.reopen()
    w1 = grid.labeling_window
    qtbot.addWidget(w1)
    w1._set_point("eye_left", 10.0, 10.0)
    grid.set_current(1)
    grid.reopen()
    w2 = grid.labeling_window
    qtbot.addWidget(w2)
    w2._set_point("eye_left", 20.0, 20.0)
    w2.close()
    w1.close()
    labels = project.labels(vid)
    np.testing.assert_allclose(labels[3].xy[0], [10.0, 10.0])
    np.testing.assert_allclose(labels[5].xy[0], [20.0, 20.0])


def test_two_open_windows_on_one_video_keep_both_edits(qtbot, tmp_path):
    """Two windows open at once (no ordering of opens and closes helps): each writes only its own frame."""
    project, vid = _project(tmp_path)
    w1 = LabelingWindow(project, [(vid, 3)])
    w2 = LabelingWindow(project, [(vid, 5)])
    qtbot.addWidget(w1)
    qtbot.addWidget(w2)
    w1._set_point("eye_left", 10.0, 10.0)
    w2._set_point("eye_left", 20.0, 20.0)
    assert w1.save() and w2.save()
    labels = project.labels(vid)
    np.testing.assert_allclose(labels[3].xy[0], [10.0, 10.0])
    np.testing.assert_allclose(labels[5].xy[0], [20.0, 20.0])


def test_main_labeling_window_does_not_revert_a_grid_relabel(qtbot, tmp_path):
    """The main labeling window is open over frames 3 and 5 while the grid relabels frame 3; closing the main
    window (after editing frame 5) keeps the grid's edit of frame 3."""
    project, vid = _project(tmp_path)
    main = LabelingWindow(project, [(vid, 3), (vid, 5)])
    qtbot.addWidget(main)
    main.show()
    grid = _grid(qtbot, project)
    grid.set_current(0)
    grid.reopen()
    relabel = grid.labeling_window
    qtbot.addWidget(relabel)
    relabel._set_point("eye_left", 10.0, 10.0)
    relabel.close()
    main.go_to(1)
    main._set_point("eye_left", 20.0, 20.0)
    main.close()
    labels = project.labels(vid)
    np.testing.assert_allclose(labels[3].xy[0], [10.0, 10.0])
    np.testing.assert_allclose(labels[5].xy[0], [20.0, 20.0])


def test_grid_reopen_on_the_same_frame_raises_the_open_window(qtbot, tmp_path):
    project, vid = _project(tmp_path)
    grid = _grid(qtbot, project)
    grid.set_current(0)
    grid.reopen()
    first = grid.labeling_window
    qtbot.addWidget(first)
    first._set_point("eye_left", 10.0, 10.0)
    grid.reopen()
    assert grid.labeling_window is first
    assert _open_windows(project) == [first]
    assert first._current().edited  # the unsaved edit is still there


def test_grid_reopen_of_another_frame_does_not_stack_windows(qtbot, tmp_path):
    """Reopening another tile closes (and so saves) the open labeling window; one window stays open."""
    project, vid = _project(tmp_path)
    grid = _grid(qtbot, project)
    grid.set_current(0)
    grid.reopen()
    first = grid.labeling_window
    qtbot.addWidget(first)
    first._set_point("eye_left", 10.0, 10.0)
    grid.set_current(1)
    grid.reopen()
    second = grid.labeling_window
    qtbot.addWidget(second)
    assert second is not first and _open_windows(project) == [second]
    np.testing.assert_allclose(project.labels(vid)[3].xy[0], [10.0, 10.0])
