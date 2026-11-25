"""Acceptance tests for the demo run (ticket #6 task 3; #1 user story 30).

Videos come from tests/synthetic.py write_avi: frame i is uniform grey 10*i (64x48). The FakePredictor
(tests/fakes.py) puts every keypoint at (frame.mean(), frame.shape[0]) + offset, so the frame the predictor saw
and the offset it got are read straight off the returned pose and its recorded calls. Expected values are the
literals of the ticket: invert of grey 20 is 235 (abs 1 for rounding); crop (10, 20, 30, 20) gives a (20, 30)
frame and offset (10, 20).
"""

from __future__ import annotations

import tempfile

import numpy as np
import pytest
from fakes import FakePredictor
from synthetic import write_avi

from fintrack.core import (
    AdjustmentRecipe,
    Pose,
    ScoreMaps,
    demo_frames,
    demo_run,
    open_video,
    tail_chain_search,
)


@pytest.fixture
def video(tmp_path):
    with open_video(write_avi(tmp_path / "v.avi", n=20)) as v:
        yield v


# --- helper check: FakePredictor ------------------------------------------------------------------------------

def test_fake_predictor_scoremaps_decode_to_its_pose():
    """Helper check (not a demo behavior): tail_chain_search on FakePredictor's scoremaps returns its pose."""
    fake = FakePredictor()
    frame = np.full((20, 30), 100, np.uint8)
    pred = fake.predict([frame], return_scoremaps=True, offset=(10.0, 20.0))[0]
    assert isinstance(pred.scoremaps, ScoreMaps)
    decoded = tail_chain_search(pred.scoremaps)
    assert np.allclose(decoded.xy, pred.pose.xy) and np.allclose(decoded.likelihood, 0.5)


# --- demo_frames ----------------------------------------------------------------------------------------------

def test_demo_frames_window():
    assert list(demo_frames(20, 100)) == list(range(5, 36))


def test_demo_frames_clipped_at_start():
    assert demo_frames(3, 100) == range(0, 19)


def test_demo_frames_clipped_at_end():
    assert demo_frames(98, 100) == range(83, 100)


@pytest.mark.parametrize("index", [-1, 100])
def test_demo_frames_out_of_range_raises(index):
    with pytest.raises(IndexError):
        demo_frames(index, 100)


# --- demo_run -------------------------------------------------------------------------------------------------

def test_demo_run_uses_the_recipe_adjusted_frame(video):
    fake = FakePredictor()
    demo_run(video, 2, AdjustmentRecipe(invert=True), fake)
    assert abs(float(fake.calls[0][0][0].mean()) - 235) <= 1


def test_demo_run_predicts_only_the_current_frame_without_filters(video):
    fake = FakePredictor()
    demo_run(video, 10, AdjustmentRecipe(), fake)
    assert [len(call[0]) for call in fake.calls] == [1]


def test_crop_offset_added_to_pose(video):
    fake = FakePredictor()
    pose = demo_run(video, 2, AdjustmentRecipe(crop=(10, 20, 30, 20)), fake)
    frames, _, offset = fake.calls[0]
    assert (frames[0].shape, tuple(offset)) == ((20, 30), (10, 20))
    assert np.allclose(pose.xy, np.tile([20 + 10, 20 + 20], (12, 1)))  # (grey 20, height 20) + offset


def test_tail_chain_requests_scoremaps(video):
    fake = FakePredictor()
    demo_run(video, 2, AdjustmentRecipe(), fake, tail_chain=True)
    assert fake.calls[0][1] is True


def test_no_tail_chain_returns_the_predicted_pose_without_scoremaps(video):
    """Marker poses prove the returned pose is `pred.pose` untouched."""
    marker = np.full((12, 2), 7.0)
    fake = FakePredictor(poses=lambda frame: Pose(xy=marker, likelihood=np.full(12, 0.9)))
    pose = demo_run(video, 2, AdjustmentRecipe(), fake, tail_chain=False)
    assert fake.calls[0][1] is False and np.array_equal(pose.xy, marker)


def test_demo_run_writes_no_files(video, tmp_path, monkeypatch):
    cwd, tmp = tmp_path / "cwd", tmp_path / "tmp"
    cwd.mkdir()
    tmp.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    demo_run(video, 2, AdjustmentRecipe(), FakePredictor())
    assert list(cwd.iterdir()) == [] and list(tmp.iterdir()) == []
