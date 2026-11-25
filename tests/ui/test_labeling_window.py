"""Acceptance tests for the labeling window (ticket #10 of #1).

Pixel-centre convention (DeepLabCut): an integer label coordinate (x, y) is the CENTRE of pixel (x, y), i.e. scene
position (x + 0.5, y + 0.5) of the displayed image. `click_at` is the one place that applies it. The window is
resized to 800x600 so one viewport pixel is well under 0.5 frame pixels; coordinate checks use abs=0.5.
"""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QGraphicsEllipseItem, QGraphicsLineItem
from synthetic import write_avi

from fintrack.core import KEYPOINT_COLORS, KEYPOINTS, AdjustmentRecipe, Project
from fintrack.ui import LabelingWindow

TOL = 0.5  # one viewport pixel is <= ~0.1 frame pixel at 800x600; 0.5 is the pixel-centre rounding allowance


def make_project(tmp_path, size=(64, 48)):
    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([write_avi(tmp_path / "a.avi", n=20, size=size)])
    return project, vid


def open_window(qtbot, project, items):
    window = LabelingWindow(project, items)
    qtbot.addWidget(window)
    window.resize(800, 600)
    window.show()
    qtbot.waitExposed(window)
    window.view.fit()
    return window


def _scene_pos(view, x, y, origin):
    return view.mapFromScene(QPointF(x + 0.5 - origin[0], y + 0.5 - origin[1]))


def click_at(view, x, y, origin=(0, 0)):
    """Left-click the centre of pixel (x, y) of the ORIGINAL frame; origin = display origin (crop offset)."""
    QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.NoModifier, _scene_pos(view, x, y, origin))


def drag(view, start, end, origin=(0, 0)):
    p0, p1 = _scene_pos(view, *start, origin), _scene_pos(view, *end, origin)
    QTest.mousePress(view.viewport(), Qt.LeftButton, Qt.NoModifier, p0)
    QTest.mouseMove(view.viewport(), p1)
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, Qt.NoModifier, p1)


def xy(window, name):
    return window.pose().xy[KEYPOINTS.index(name)]


def press(window, key, modifier=Qt.NoModifier):
    QTest.keyClick(window.view, key, modifier)


def test_opens_on_first_item_with_empty_pose(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    window = open_window(qtbot, project, [(vid, 3), (vid, 7)])
    assert window.index == 0
    assert window.selected == "eye_left"
    assert np.isnan(window.pose().xy).all()
    assert "frame 3" in window.status_label.text() and "(1/2)" in window.status_label.text()


def test_click_places_selected_and_advances(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    window = open_window(qtbot, project, [(vid, 3), (vid, 7)])
    click_at(window.view, 20, 10)
    assert xy(window, "eye_left") == pytest.approx((20, 10), abs=TOL)
    assert window.selected == "eye_right"


def test_all_twelve_placed_then_none_selected(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    window = open_window(qtbot, project, [(vid, 3), (vid, 7)])
    for k in range(12):
        click_at(window.view, 5 + 4 * k, 10 + 2 * k)
    assert window.selected is None
    assert np.isfinite(window.pose().xy).all()


def test_drag_moves_point(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    window = open_window(qtbot, project, [(vid, 3), (vid, 7)])
    click_at(window.view, 20, 10)
    drag(window.view, (20, 10), (30, 15))
    assert xy(window, "eye_left") == pytest.approx((30, 15), abs=TOL)


def test_drag_leaves_other_points_untouched(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    window = open_window(qtbot, project, [(vid, 3), (vid, 7)])
    click_at(window.view, 20, 10)
    drag(window.view, (20, 10), (30, 15))
    assert np.isnan(xy(window, "eye_right")).all()


def test_x_marks_not_visible(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    window = open_window(qtbot, project, [(vid, 3), (vid, 7)])
    for _ in range(11):
        press(window, Qt.Key_Down)
    assert window.selected == "tail9"
    press(window, Qt.Key_X)
    assert np.isnan(xy(window, "tail9")).all()
    assert window.keypoint_list.item(11).text().endswith("(not visible)")


def test_keyboard_frame_navigation(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    window = open_window(qtbot, project, [(vid, 3), (vid, 7)])
    press(window, Qt.Key_Right)
    assert window.index == 1 and "frame 7" in window.status_label.text()
    press(window, Qt.Key_Left)
    assert window.index == 0
    press(window, Qt.Key_Left)
    assert window.index == 0


def test_keypoint_selection_keys(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    window = open_window(qtbot, project, [(vid, 3), (vid, 7)])
    press(window, Qt.Key_Down)
    assert window.selected == "eye_right"
    press(window, Qt.Key_Up)
    assert window.selected == "eye_left"


def test_toggle_original(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    project.set_recipe([vid], AdjustmentRecipe(crop=(10, 5, 40, 30)))  # adjusted 40x30, raw 64x48
    window = open_window(qtbot, project, [(vid, 3), (vid, 7)])
    press(window, Qt.Key_T)
    assert window.showing_original is True
    pixmap = window.view.frame_item.pixmap()
    assert (pixmap.width(), pixmap.height()) == (64, 48)
    press(window, Qt.Key_T)
    assert window.showing_original is False


def test_click_in_cropped_view_stores_original_pixels(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    project.set_recipe([vid], AdjustmentRecipe(crop=(10, 5, 40, 30)))
    window = open_window(qtbot, project, [(vid, 3), (vid, 7)])
    click_at(window.view, 30, 15, origin=(10, 5))  # adjusted-image pixel (20, 10)
    assert xy(window, "eye_left") == pytest.approx((30, 15), abs=TOL)


def test_zoom_keys(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    window = open_window(qtbot, project, [(vid, 3), (vid, 7)])
    fit_scale = window.view.transform().m11()
    press(window, Qt.Key_Plus)
    assert window.view.transform().m11() > fit_scale
    press(window, Qt.Key_0)
    assert window.view.transform().m11() == pytest.approx(fit_scale)


def test_skeleton_and_colours_drawn(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    window = open_window(qtbot, project, [(vid, 3), (vid, 7)])
    click_at(window.view, 20, 10)  # eye_left
    press(window, Qt.Key_Down)
    press(window, Qt.Key_Down)  # swimbladder
    click_at(window.view, 40, 25)
    items = window.view.overlay_scene.items()
    dots = [i for i in items if isinstance(i, QGraphicsEllipseItem) and i.data(Qt.ItemDataRole.UserRole) == "eye_left"]
    assert len(dots) == 1
    assert dots[0].brush().color().getRgb()[:3] == KEYPOINT_COLORS["eye_left"]
    assert any(isinstance(i, QGraphicsLineItem) for i in items)


def test_eye_warning_and_swap(qtbot, tmp_path):
    # 128x96 video: the brief's coordinates (y up to 52) do not fit the default 64x48 frame.
    project, vid = make_project(tmp_path, size=(128, 96))
    window = open_window(qtbot, project, [(vid, 3), (vid, 7)])
    for x, y in [(40, 48), (40, 52), (50, 50)]:  # head left, eye_left upper = swapped
        click_at(window.view, x, y)
    assert window.eye_warning.isVisible()
    assert "swapped" in window.eye_warning.text()
    window.swap_eyes_button.click()
    assert not window.eye_warning.isVisible()
    assert xy(window, "eye_left") == pytest.approx((40, 52), abs=TOL)


def test_edits_saved_on_ctrl_s(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    window = open_window(qtbot, project, [(vid, 3), (vid, 7)])
    window.activateWindow()
    click_at(window.view, 20, 10)
    click_at(window.view, 30, 12)
    press(window, Qt.Key_S, Qt.ControlModifier)
    saved = project.labels(vid)[3].xy
    assert saved[0] == pytest.approx((20, 10), abs=TOL) and saved[1] == pytest.approx((30, 12), abs=TOL)


def test_edits_saved_on_close(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    window = open_window(qtbot, project, [(vid, 3), (vid, 7)])
    click_at(window.view, 20, 10)
    press(window, Qt.Key_Right)
    click_at(window.view, 25, 20)
    window.close()
    labels = Project.open(project.folder).labels(vid)
    assert sorted(labels) == [3, 7]


def test_untouched_frames_not_saved(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    window = open_window(qtbot, project, [(vid, 3), (vid, 7)])
    press(window, Qt.Key_Right)
    press(window, Qt.Key_Left)
    window.close()
    assert project.labels(vid) == {}
    assert not (project.folder / "labels").exists()
