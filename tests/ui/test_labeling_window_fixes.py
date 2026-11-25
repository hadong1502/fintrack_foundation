"""Fix-round tests for the labeling window: out-of-image input, save failures, merge, hit-testing at zoom."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
from synthetic import write_avi

from fintrack.core import KEYPOINTS, AdjustmentRecipe, Pose, Project
from fintrack.ui import LabelingWindow

TOL = 0.5


def make_project(tmp_path, names=("a",), size=(64, 48)):
    project = Project.create(tmp_path / "proj")
    ids = project.add_videos([write_avi(tmp_path / f"{n}.avi", n=20, size=size) for n in names])
    return project, ids


def open_window(qtbot, project, items, size=(800, 600)):
    window = LabelingWindow(project, items)
    qtbot.addWidget(window)
    window.resize(*size)
    window.show()
    qtbot.waitExposed(window)
    window.view.fit()
    return window


def vpos(view, x, y, origin=(0, 0)):
    return view.mapFromScene(QPointF(x + 0.5 - origin[0], y + 0.5 - origin[1]))


def click_view(view, pos):
    QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.NoModifier, pos)


def drag_view(view, p0, p1):
    QTest.mousePress(view.viewport(), Qt.LeftButton, Qt.NoModifier, p0)
    QTest.mouseMove(view.viewport(), p1)
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, Qt.NoModifier, p1)


def xy(window, name):
    return window.pose().xy[KEYPOINTS.index(name)]


def pose_with(**points):
    p = Pose.empty()
    for name, v in points.items():
        p.xy[KEYPOINTS.index(name)] = v
    return p


def test_click_outside_image_does_nothing(qtbot, tmp_path):
    project, (vid,) = make_project(tmp_path)
    window = open_window(qtbot, project, [(vid, 3)], size=(1000, 400))  # wide window: letterbox left/right
    outside = QPoint(5, 200)
    assert window.view.mapToScene(outside).x() < 0
    click_view(window.view, outside)
    assert np.isnan(window.pose().xy).all()
    assert window.selected == "eye_left"


def test_drag_past_edge_is_clamped(qtbot, tmp_path):
    project, (vid,) = make_project(tmp_path)
    window = open_window(qtbot, project, [(vid, 3)], size=(1000, 400))
    click_view(window.view, vpos(window.view, 20, 10))
    drag_view(window.view, vpos(window.view, 20, 10), QPoint(2, 2))
    assert xy(window, "eye_left") == pytest.approx((0, 0), abs=0.01)
    drag_view(window.view, vpos(window.view, 0, 0), QPoint(990, 395))
    assert xy(window, "eye_left") == pytest.approx((63, 47), abs=0.01)


def test_drag_clamps_to_original_frame_in_cropped_view(qtbot, tmp_path):
    project, (vid,) = make_project(tmp_path)
    project.set_recipe([vid], AdjustmentRecipe(crop=(10, 5, 40, 30)))
    window = open_window(qtbot, project, [(vid, 3)], size=(1000, 400))
    click_view(window.view, vpos(window.view, 30, 15, (10, 5)))
    drag_view(window.view, vpos(window.view, 30, 15, (10, 5)), QPoint(990, 395))
    x, y = xy(window, "eye_left")
    assert 10 + 39 <= x <= 63 and 5 + 29 <= y <= 47  # beyond the crop edge but inside the original frame


def test_save_failure_shows_message_and_keeps_edits(qtbot, tmp_path, monkeypatch):
    project, (vid,) = make_project(tmp_path)
    window = open_window(qtbot, project, [(vid, 3), (vid, 7)])
    click_view(window.view, vpos(window.view, 20, 10))
    real = project.save_labels

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(project, "save_labels", boom)
    QTest.keyClick(window.view, Qt.Key_S, Qt.ControlModifier)
    assert "Could not save labels: disk full" in window.status_label.text()
    monkeypatch.setattr(project, "save_labels", real)  # retried on the next save
    QTest.keyClick(window.view, Qt.Key_S, Qt.ControlModifier)
    assert 3 in project.labels(vid)
    assert "Could not save" not in window.status_label.text()


def test_video_switch_with_failing_save_still_navigates(qtbot, tmp_path, monkeypatch):
    project, (a, b) = make_project(tmp_path, names=("a", "b"))
    window = open_window(qtbot, project, [(a, 3), (b, 4)])
    click_view(window.view, vpos(window.view, 20, 10))
    monkeypatch.setattr(project, "save_labels", lambda *a, **k: (_ for _ in ()).throw(OSError("locked")))
    window.confirm_discard = lambda reason: True  # the save still fails at teardown: never open a modal dialog
    QTest.keyClick(window.view, Qt.Key_Right)
    assert window.index == 1
    assert "Could not save labels: locked" in window.status_label.text()


def test_close_with_failing_save_asks_before_discarding(qtbot, tmp_path, monkeypatch):
    project, (vid,) = make_project(tmp_path)
    window = open_window(qtbot, project, [(vid, 3)])
    click_view(window.view, vpos(window.view, 20, 10))
    monkeypatch.setattr(project, "save_labels", lambda *a, **k: (_ for _ in ()).throw(OSError("locked")))
    window.confirm_discard = lambda reason: False
    window.close()
    assert window.isVisible()
    assert xy(window, "eye_left") == pytest.approx((20, 10), abs=TOL)
    window.confirm_discard = lambda reason: True
    window.close()
    assert not window.isVisible()


def test_save_merges_with_existing_labels(qtbot, tmp_path):
    project, (vid,) = make_project(tmp_path)
    project.save_labels(vid, {5: pose_with(eye_left=(10, 10))})
    window = open_window(qtbot, project, [(vid, 3)])
    click_view(window.view, vpos(window.view, 20, 10))
    window.save()
    labels = project.labels(vid)
    assert sorted(labels) == [3, 5]
    assert labels[5].xy[0] == pytest.approx((10, 10))


def test_save_on_switching_video(qtbot, tmp_path):
    project, (a, b) = make_project(tmp_path, names=("a", "b"))
    window = open_window(qtbot, project, [(a, 3), (b, 4)])
    click_view(window.view, vpos(window.view, 20, 10))
    assert project.labels(a) == {}  # nothing written yet
    QTest.keyClick(window.view, Qt.Key_Right)
    assert sorted(project.labels(a)) == [3]
    assert project.labels(b) == {}


def test_hit_test_at_zoom_grabs_near_point_and_places_far_click(qtbot, tmp_path):
    project, (vid,) = make_project(tmp_path)
    window = open_window(qtbot, project, [(vid, 3)])
    click_view(window.view, vpos(window.view, 20, 10))  # eye_left; selected -> eye_right
    for _ in range(4):
        QTest.keyClick(window.view, Qt.Key_Plus)
    centre = window.view.mapFromScene(QPointF(20.5, 10.5))
    drag_view(window.view, centre + QPoint(4, 0), centre + QPoint(4, 0) + QPoint(8, 0))  # 4 px away: grabs
    assert np.isnan(xy(window, "eye_right")).all() and window.selected == "eye_left"
    assert np.isfinite(xy(window, "eye_left")).all()
    window.keypoint_list.setCurrentRow(1)
    window._select("eye_right")
    ox, oy = xy(window, "eye_left")  # the dragged point moved: click 10 screen px from its new position
    moved = window.view.mapFromScene(QPointF(ox + 0.5, oy + 0.5))
    click_view(window.view, moved + QPoint(0, 10))  # 10 px away: places
    assert np.isfinite(xy(window, "eye_right")).all()


def test_drag_after_toggle_original_in_cropped_view(qtbot, tmp_path):
    project, (vid,) = make_project(tmp_path)
    project.set_recipe([vid], AdjustmentRecipe(crop=(10, 5, 40, 30)))
    window = open_window(qtbot, project, [(vid, 3)])
    click_view(window.view, vpos(window.view, 30, 15, (10, 5)))
    QTest.keyClick(window.view, Qt.Key_T)
    window.view.fit()
    drag_view(window.view, vpos(window.view, 30, 15), vpos(window.view, 40, 25))
    assert xy(window, "eye_left") == pytest.approx((40, 25), abs=TOL)


def test_click_on_image_edge_is_clamped(qtbot, tmp_path):
    # Carry from the Task 2 re-review: the outer half-pixel border clamps to [0, w-1] x [0, h-1] like drags.
    project, (vid,) = make_project(tmp_path)  # 64x48, uncropped
    window = open_window(qtbot, project, [(vid, 3)])
    click_view(window.view, window.view.mapFromScene(QPointF(64 - 0.1, 48 - 0.1)))
    assert xy(window, "eye_left") == pytest.approx((63, 47), abs=0.01)
