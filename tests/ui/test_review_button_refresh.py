"""Round-2 R2-0 (#1): "Review labels" (and "Label frames") must follow the project's labels without any other user
action: the Fine-tune panel refreshes when the labeling window saves (Ctrl+S, moving to another video), when it
closes, and when the review grid closes."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from synthetic import write_avi

from fintrack.core import KEYPOINTS, Pose, Project
from fintrack.ui import MainWindow


def _panel(qtbot, project, vid):
    window = MainWindow(project)
    qtbot.addWidget(window)
    workspace = window.finetune_workspace
    workspace.videos.set_current(vid)
    return workspace.selection_panel


def _project(tmp_path, videos=1):
    project = Project.create(tmp_path / "proj")
    ids = project.add_videos([write_avi(tmp_path / f"v{k}.avi", n=20) for k in range(videos)])
    for vid in ids:
        project.add_frames(vid, [5], "manual")
    return project, ids


def _open_labeling(qtbot, panel):
    panel.label_button.click()
    window = panel.labeling_window
    assert window is not None
    qtbot.addWidget(window)
    qtbot.waitExposed(window)
    return window


def test_ctrl_s_in_the_labeling_window_enables_review(qtbot, tmp_path):
    project, (vid,) = _project(tmp_path)
    panel = _panel(qtbot, project, vid)
    assert not panel.review_button.isEnabled()
    window = _open_labeling(qtbot, panel)
    window.view.pointPlaced.emit(KEYPOINTS[0], 10.0, 10.0)
    QTest.keyClick(window, Qt.Key_S, Qt.ControlModifier)
    assert project.labels(vid)
    assert panel.review_button.isEnabled()


def test_moving_to_another_video_in_the_labeling_window_enables_review(qtbot, tmp_path):
    project, (a, _b) = _project(tmp_path, videos=2)
    panel = _panel(qtbot, project, a)
    window = _open_labeling(qtbot, panel)
    window.view.pointPlaced.emit(KEYPOINTS[0], 10.0, 10.0)
    QTest.keyClick(window, Qt.Key_Right)  # the next item is on the other video: leaving video a saves it
    assert project.labels(a)
    assert panel.review_button.isEnabled()


def test_closing_the_labeling_window_enables_review(qtbot, tmp_path):
    project, (vid,) = _project(tmp_path)
    panel = _panel(qtbot, project, vid)
    window = _open_labeling(qtbot, panel)
    window.view.pointPlaced.emit(KEYPOINTS[0], 10.0, 10.0)
    window.close()
    qtbot.waitUntil(lambda: panel.review_button.isEnabled())


def test_labels_removed_elsewhere_disable_review_when_the_review_grid_closes(qtbot, tmp_path):
    project, (vid,) = _project(tmp_path)
    project.save_labels(vid, {5: Pose(xy=np.full((len(KEYPOINTS), 2), 10.0))})
    panel = _panel(qtbot, project, vid)
    assert panel.review_button.isEnabled()
    panel.review_button.click()
    grid = panel.review_grid
    qtbot.addWidget(grid)
    project.save_labels(vid, {})  # e.g. removed by another window while the grid was open
    grid.close()
    qtbot.waitUntil(lambda: not panel.review_button.isEnabled())
