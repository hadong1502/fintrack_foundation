"""Final-review fixes for ticket #10: missing videos, visible save state, busy feedback, fresh recipe, DLC key."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fakes import FakePredictor
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QTest
from synthetic import write_avi
from test_labeling_prefill import FakeLibrary, OffsetFake, fixed_pose, make_panel

from fintrack.core import KEYPOINTS, AdjustmentRecipe, Pose, Project
from fintrack.ui import LabelingWindow
from fintrack.ui.labeling_window import LEGEND, STATE_EMPTY, STATE_LABELED, STATE_PREDICTION


def two_videos(tmp_path, missing=()):
    project = Project.create(tmp_path / "proj")
    paths = [write_avi(tmp_path / f"{n}.avi", n=25, size=(64, 48)) for n in ("a", "b")]
    ids = project.add_videos(paths)
    for v in ids:
        project.set_frame_selection(v, [3, 7])
    for m in missing:
        paths[m].unlink()
    return project, ids


def shown(qtbot, window):
    qtbot.addWidget(window)
    window.resize(800, 600)
    window.show()
    qtbot.waitExposed(window)
    window.view.fit()
    return window


def press(window, key):
    QTest.keyClick(window.view, key, Qt.NoModifier)


def click_scene(window, x, y):
    pos = window.view.mapFromScene(QPointF(x + 0.5, y + 0.5))
    QTest.mouseClick(window.view.viewport(), Qt.LeftButton, Qt.NoModifier, pos)


# -- I1: missing videos ----------------------------------------------------------------------------------------
def test_first_video_missing_is_skipped_with_message(qtbot, tmp_path):
    project, (a, b) = two_videos(tmp_path, missing=[0])
    panel = make_panel(qtbot, project, b, lambda i, d: OffsetFake())
    panel.open_labeling()
    qtbot.addWidget(panel.labeling_window)
    assert f"Skipped {a}" in panel.status_label.text()
    assert panel.labeling_window.items == [(b, 3), (b, 7)]


def test_all_videos_missing_opens_no_window(qtbot, tmp_path):
    project, (a, b) = two_videos(tmp_path, missing=[0, 1])
    panel = make_panel(qtbot, project, b, lambda i, d: OffsetFake())
    panel.open_labeling()
    assert panel.labeling_window is None
    assert f"Skipped {a}" in panel.status_label.text() and f"Skipped {b}" in panel.status_label.text()


def test_stepping_onto_missing_video_shows_message_and_ignores_edits(qtbot, tmp_path):
    project, (a, b) = two_videos(tmp_path)
    window = shown(qtbot, LabelingWindow(project, [(a, 3), (b, 3)], None))
    (tmp_path / "b.avi").unlink()
    press(window, Qt.Key_Right)
    text = window.status_label.text()
    assert window.index == 1 and f"{b} frame 3" in text and "Cannot show" in text
    assert window.view.frame_item.pixmap().isNull() and window.view._message_item is not None


def test_click_and_keys_on_missing_frame_record_nothing(qtbot, tmp_path):
    project, (a, b) = two_videos(tmp_path)
    window = shown(qtbot, LabelingWindow(project, [(a, 3), (b, 3)], None))
    (tmp_path / "b.avi").unlink()
    press(window, Qt.Key_Right)
    click_scene(window, 20, 10)
    press(window, Qt.Key_X)
    press(window, Qt.Key_Return)
    window.swap_eyes()
    window.view._grabbed = None
    assert np.isnan(window.pose().xy).all()
    assert window.close() and project.labels(b) == {}


# -- I2: visible state, legend, buttons --------------------------------------------------------------------------
def test_state_prediction_only(qtbot, tmp_path):
    project, (a, _) = two_videos(tmp_path)
    window = shown(qtbot, LabelingWindow(project, [(a, 3)], OffsetFake()))
    assert STATE_PREDICTION in window.status_label.text()


def test_state_labeled_after_accept(qtbot, tmp_path):
    project, (a, _) = two_videos(tmp_path)
    window = shown(qtbot, LabelingWindow(project, [(a, 3)], OffsetFake()))
    press(window, Qt.Key_Return)
    assert STATE_LABELED in window.status_label.text()


def test_state_labeled_for_saved_frame(qtbot, tmp_path):
    project, (a, _) = two_videos(tmp_path)
    project.save_labels(a, {3: Pose(xy=fixed_pose().xy)})
    window = shown(qtbot, LabelingWindow(project, [(a, 3)], OffsetFake()))
    assert STATE_LABELED in window.status_label.text()


def test_state_no_labels_without_model(qtbot, tmp_path):
    project, (a, _) = two_videos(tmp_path)
    window = shown(qtbot, LabelingWindow(project, [(a, 3)], None))
    assert STATE_EMPTY in window.status_label.text()


def test_state_stays_labeled_after_save(qtbot, tmp_path):
    project, (a, _) = two_videos(tmp_path)
    window = shown(qtbot, LabelingWindow(project, [(a, 3)], OffsetFake()))
    press(window, Qt.Key_Return)
    window.save()
    assert STATE_LABELED in window.status_label.text() and STATE_PREDICTION not in window.status_label.text()


def test_legend_shown(qtbot, tmp_path):
    project, (a, _) = two_videos(tmp_path)
    window = shown(qtbot, LabelingWindow(project, [(a, 3)], None))
    assert window.legend_label.text() == LEGEND and "Enter accept" in LEGEND and "Ctrl+S save" in LEGEND


def test_next_and_previous_buttons(qtbot, tmp_path):
    project, (a, _) = two_videos(tmp_path)
    window = shown(qtbot, LabelingWindow(project, [(a, 3), (a, 7)], None))
    window.next_button.click()
    assert window.index == 1
    window.prev_button.click()
    assert window.index == 0


def test_accept_button_like_enter(qtbot, tmp_path):
    project, (a, _) = two_videos(tmp_path)
    window = shown(qtbot, LabelingWindow(project, [(a, 3)], OffsetFake()))
    window.accept_button.click()
    window.close()
    assert set(project.labels(a)) == {3}


def test_show_original_button_in_sync_with_t(qtbot, tmp_path):
    project, (a, _) = two_videos(tmp_path)
    window = shown(qtbot, LabelingWindow(project, [(a, 3)], None))
    window.original_button.click()
    assert window.showing_original and window.original_button.isChecked()
    press(window, Qt.Key_T)
    assert not window.showing_original and not window.original_button.isChecked()


# -- m1: busy feedback ---------------------------------------------------------------------------------------------
def test_wait_cursor_and_loading_status_during_model_load(qtbot, tmp_path):
    project, (a, _) = two_videos(tmp_path)
    seen = {}
    holder = {}

    def factory(info, device):
        cursor = QGuiApplication.overrideCursor()
        seen["cursor"] = None if cursor is None else cursor.shape()
        seen["status"] = holder["panel"].status_label.text()
        return OffsetFake()

    panel = make_panel(qtbot, project, a, factory)
    holder["panel"] = panel
    panel.open_labeling()
    qtbot.addWidget(panel.labeling_window)
    assert seen == {"cursor": Qt.WaitCursor, "status": "Loading model..."}
    assert QGuiApplication.overrideCursor() is None


def test_cursor_restored_when_model_fails(qtbot, tmp_path):
    project, (a, _) = two_videos(tmp_path)

    def broken(info, device):
        raise RuntimeError("boom")

    panel = make_panel(qtbot, project, a, broken)
    panel.open_labeling()
    qtbot.addWidget(panel.labeling_window)
    assert QGuiApplication.overrideCursor() is None


def test_wait_cursor_during_save(qtbot, tmp_path, monkeypatch):
    project, (a, _) = two_videos(tmp_path)
    window = shown(qtbot, LabelingWindow(project, [(a, 3)], OffsetFake()))
    press(window, Qt.Key_Return)
    seen = []
    real = project.save_labels

    def spy(video, labels):
        cursor = QGuiApplication.overrideCursor()
        seen.append(None if cursor is None else cursor.shape())
        return real(video, labels)

    monkeypatch.setattr(project, "save_labels", spy)
    window.save()
    assert seen == [Qt.WaitCursor] and QGuiApplication.overrideCursor() is None


# -- m2: message cleared on later success --------------------------------------------------------------------------
def test_model_message_only_for_failed_frames(qtbot, tmp_path):
    project, (a, _) = two_videos(tmp_path)

    def flaky(frame):
        if frame.mean() < 40:  # frame 3 is grey 30, frame 7 grey 70
            raise RuntimeError("bad frame")
        return fixed_pose()

    window = shown(qtbot, LabelingWindow(project, [(a, 3), (a, 7)], FakePredictor(poses=flaky)))
    assert "No model prediction: bad frame" in window.status_label.text()
    press(window, Qt.Key_Right)
    assert "No model prediction" not in window.status_label.text()
    press(window, Qt.Key_Left)
    assert "No model prediction: bad frame" in window.status_label.text()


# -- m3: label button follows the selection ------------------------------------------------------------------------
def test_label_button_enabled_after_add_frame_only(qtbot, tmp_path):
    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([write_avi(tmp_path / "a.avi", n=25, size=(64, 48))])
    panel = make_panel(qtbot, project, vid, lambda i, d: OffsetFake())
    assert not panel.label_button.isEnabled()
    panel.add_current_frame()
    assert panel.label_button.isEnabled()
    panel.list.selectAll()
    panel.remove_selected()
    assert not panel.label_button.isEnabled()


# -- recipe read afresh ---------------------------------------------------------------------------------------------
def test_recipe_change_picked_up_on_return(qtbot, tmp_path):
    project, (a, _) = two_videos(tmp_path)
    window = shown(qtbot, LabelingWindow(project, [(a, 3), (a, 7)], None))
    assert window.view.frame_item.pixmap().toImage().pixelColor(0, 0).red() == 30
    project.set_recipe([a], AdjustmentRecipe(invert=True))
    press(window, Qt.Key_Right)
    press(window, Qt.Key_Left)
    assert window.view.frame_item.pixmap().toImage().pixelColor(0, 0).red() == 225


# -- DLC reads the file with no key ----------------------------------------------------------------------------------
def test_saved_collected_data_reads_without_key(qtbot, tmp_path):
    project, (a, _) = two_videos(tmp_path)
    window = shown(qtbot, LabelingWindow(project, [(a, 3)], OffsetFake()))
    press(window, Qt.Key_Return)
    window.close()
    h5 = next((tmp_path / "proj").rglob("CollectedData_fintrack.h5"))
    df = pd.read_hdf(h5)
    assert df.shape[0] == 1 and df.shape[1] == 2 * len(KEYPOINTS)
    assert df.iloc[0, 0] == pytest.approx(40, abs=0.5)
