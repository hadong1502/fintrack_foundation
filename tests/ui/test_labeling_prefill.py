"""Acceptance tests for prediction pre-fill and opening the labeling window from the frame selection (ticket #10 of #1).

The model is a test-local FakePredictor subclass (no model package needed) that returns fixed poses plus the crop
offset it is given, so poses come back in original pixels like the real Predictor's.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from fakes import FakePredictor
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from synthetic import write_avi

from fintrack.core import KEYPOINTS, AdjustmentRecipe, ModelError, Pose, Project
from fintrack.ui import LabelingWindow, MainWindow
from fintrack.ui.frame_selection_panel import FrameSelectionPanel

TOL = 0.5


def fixed_pose(offset=(0.0, 0.0)) -> Pose:
    """Eyes (40, 52)/(40, 48), swim bladder (50, 50), tail k at (50 + 2k, 50), all + offset; likelihood 0.9."""
    xy = np.array([(40, 52), (40, 48), (50, 50)] + [(50 + 2 * k, 50) for k in range(1, 10)], float)
    return Pose(xy=xy + np.asarray(offset, float), likelihood=np.full(len(KEYPOINTS), 0.9))


class OffsetFake(FakePredictor):
    """FakePredictor whose poses are `fixed_pose` shifted by the offset of the call (shared fake left untouched)."""

    def __init__(self):
        super().__init__(poses=lambda frame: fixed_pose(self._offset))
        self._offset = (0.0, 0.0)

    def predict(self, frames, return_scoremaps: bool = False, offset=(0.0, 0.0)):
        self._offset = offset
        return super().predict(frames, return_scoremaps, offset)


def make_project(tmp_path, frames=(3, 7)):
    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([write_avi(tmp_path / "a.avi", n=25, size=(64, 48))])
    project.set_frame_selection(vid, list(frames))
    return project, vid


def open_window(qtbot, project, vid, predictor, **kw):
    window = LabelingWindow(project, [(vid, 3), (vid, 7)], predictor, **kw)
    qtbot.addWidget(window)
    window.resize(800, 600)
    window.show()
    qtbot.waitExposed(window)
    window.view.fit()
    return window


def xy(window, name):
    return window.pose().xy[KEYPOINTS.index(name)]


def press(window, key):
    QTest.keyClick(window.view, key, Qt.NoModifier)


class FakeLibrary:
    """A library whose default model is a placeholder; the factory never reads it."""

    def default(self):
        return SimpleNamespace(name="fake-model")


def make_panel(qtbot, project, vid, factory, library=None):
    window = MainWindow(project)
    qtbot.addWidget(window)
    workspace = window.finetune_workspace
    workspace.videos.set_current(vid)
    panel = FrameSelectionPanel(
        workspace, FakeLibrary() if library is None else library, None, predictor_factory=factory
    )
    qtbot.addWidget(panel)
    panel.refresh()
    return panel


def test_frames_prefilled_with_prediction(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    window = open_window(qtbot, project, vid, OffsetFake())
    assert xy(window, "eye_left") == pytest.approx((40, 52), abs=TOL)


def test_prefill_places_all_twelve_points(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    window = open_window(qtbot, project, vid, OffsetFake())
    assert np.isfinite(window.pose().xy).all()


def test_prediction_uses_crop_offset(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    project.set_recipe([vid], AdjustmentRecipe(crop=(10, 5, 40, 30)))
    fake = OffsetFake()
    open_window(qtbot, project, vid, fake)
    assert fake.calls[0][2] == (10, 5)


def test_prediction_in_cropped_view_stored_in_original_pixels(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    project.set_recipe([vid], AdjustmentRecipe(crop=(10, 5, 40, 30)))
    window = open_window(qtbot, project, vid, OffsetFake())
    assert xy(window, "eye_left") == pytest.approx((50, 57), abs=TOL)  # (40, 52) + offset (10, 5)


def test_prediction_runs_lazily_per_frame(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    fake = OffsetFake()
    open_window(qtbot, project, vid, fake)
    assert len(fake.calls) == 1  # only the first item is shown


def test_saved_labels_win_over_prediction(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    saved = Pose.empty()
    saved.xy[:] = np.array([(5.0, 6.0 + k) for k in range(12)])
    project.save_labels(vid, {3: saved})
    window = open_window(qtbot, project, vid, OffsetFake())
    assert xy(window, "eye_left") == pytest.approx((5, 6), abs=TOL)


def test_prefill_not_saved_when_only_viewed(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    window = open_window(qtbot, project, vid, OffsetFake())
    window.close()
    assert project.labels(vid) == {}


def test_enter_accepts_frame_as_is(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    window = open_window(qtbot, project, vid, OffsetFake())
    press(window, Qt.Key_Return)
    window.close()
    assert set(project.labels(vid)) == {3}


def test_accepted_frame_saved_with_predicted_pose(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    window = open_window(qtbot, project, vid, OffsetFake())
    press(window, Qt.Key_Return)
    window.close()
    assert project.labels(vid)[3].xy[0] == pytest.approx((40, 52), abs=TOL)


def test_prediction_cached_per_frame(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    fake = OffsetFake()
    window = open_window(qtbot, project, vid, fake)
    press(window, Qt.Key_Right)
    press(window, Qt.Key_Left)
    assert len(fake.calls) == 2


def test_opens_without_model(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    window = open_window(qtbot, project, vid, None)
    assert np.isnan(window.pose().xy).all()


def test_model_error_shown_not_raised(qtbot, tmp_path):
    project, vid = make_project(tmp_path)

    def broken(info, device):
        raise ModelError("boom")

    panel = make_panel(qtbot, project, vid, broken)
    panel.open_labeling()
    qtbot.addWidget(panel.labeling_window)
    assert "No model prediction: boom" in panel.labeling_window.status_label.text()


def test_no_library_model_opens_with_message(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    panel = make_panel(qtbot, project, vid, OffsetFake, library=SimpleNamespace(default=lambda: None))
    panel.open_labeling()
    qtbot.addWidget(panel.labeling_window)
    assert "No model prediction" in panel.labeling_window.status_label.text()


def test_label_button_enabled_with_selection(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    panel = make_panel(qtbot, project, vid, lambda info, dev: OffsetFake())
    assert panel.label_button.text() == "Label frames" and panel.label_button.isEnabled()


def test_label_button_disabled_without_selection(qtbot, tmp_path):
    project, vid = make_project(tmp_path, frames=())
    panel = make_panel(qtbot, project, vid, lambda info, dev: OffsetFake())
    assert not panel.label_button.isEnabled()


def test_label_button_opens_window_over_selection(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    panel = make_panel(qtbot, project, vid, lambda info, dev: OffsetFake())
    panel.label_button.click()
    qtbot.addWidget(panel.labeling_window)
    assert isinstance(panel.labeling_window, LabelingWindow) and panel.labeling_window.items == [(vid, 3), (vid, 7)]


def test_labeling_window_none_before_opening(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    panel = make_panel(qtbot, project, vid, lambda info, dev: OffsetFake())
    assert panel.labeling_window is None


def test_open_labeling_prefills_from_factory_predictor(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    panel = make_panel(qtbot, project, vid, lambda info, dev: OffsetFake())
    panel.open_labeling()
    qtbot.addWidget(panel.labeling_window)
    assert xy(panel.labeling_window, "eye_left") == pytest.approx((40, 52), abs=TOL)


def test_open_labeling_saves_nothing(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    panel = make_panel(qtbot, project, vid, lambda info, dev: OffsetFake())
    panel.open_labeling()
    qtbot.addWidget(panel.labeling_window)
    assert project.labels(vid) == {}


def test_open_labeling_reuses_predictor_cache(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    made = []

    def factory(info, device):
        made.append(1)
        return OffsetFake()

    panel = make_panel(qtbot, project, vid, factory)
    panel.open_labeling()
    qtbot.addWidget(panel.labeling_window)
    panel.labeling_window.close()
    panel.open_labeling()
    qtbot.addWidget(panel.labeling_window)
    assert len(made) == 1


def test_release_closes_and_saves_labeling_window(qtbot, tmp_path):
    project, vid = make_project(tmp_path)
    panel = make_panel(qtbot, project, vid, lambda info, dev: OffsetFake())
    panel.open_labeling()
    window = panel.labeling_window
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)
    window.view.fit()
    pos = window.view.mapFromScene(QPointF(20.5, 10.5))  # an edit on frame 3: place a point
    QTest.mouseClick(window.view.viewport(), Qt.LeftButton, Qt.NoModifier, pos)
    panel.release()
    assert not window.isVisible() and 3 in project.labels(vid)
