"""Acceptance tests for the filtered demo run (ticket #7 task 2; #1 user story 30, ticket #7 AC).

Video: write_avi(n=25), frame i is uniform grey 10*i, identity recipe. The fake predictor maps a frame to
i = round(frame.mean() / 10) and puts keypoint k at (100 + 2i, 50 + 10k), likelihood 0.9, except keypoint 11 at
(600, 600) on the jump frame. Expected values are analytic: the jump is removed and the gap filled linearly
between the neighbouring frames, so keypoint 11 sits at (100 + 2*frame, 160). tail_chain=False throughout.
"""

from __future__ import annotations

import numpy as np
import pytest
from fakes import FakePredictor
from synthetic import write_avi

from fintrack.core import (
    DEFAULT_FILTERS,
    AdjustmentRecipe,
    FilterSettings,
    Pose,
    demo_frames,
    demo_result,
    demo_run,
    open_video,
)

N = 25
RECIPE = AdjustmentRecipe()


@pytest.fixture
def video(tmp_path):
    with open_video(write_avi(tmp_path / "v.avi", n=N)) as v:
        yield v


def _predictor(jump=None, likelihood=0.9):
    def poses(frame):
        i = round(float(frame.mean()) / 10)
        xy = np.array([[100.0 + 2 * i, 50.0 + 10 * k] for k in range(12)])
        if i == jump:
            xy[11] = (600.0, 600.0)
        return Pose(xy=xy, likelihood=np.full(12, likelihood))

    return FakePredictor(poses=poses)


def _frames_predicted(fake):
    return sum(len(frames) for frames, _, _ in fake.calls)


def test_demo_without_filters_returns_raw_pose(video):
    pose, flags = demo_result(video, 10, RECIPE, _predictor(jump=10), None, tail_chain=False)
    assert np.allclose(pose.xy[11], (600, 600))
    assert not flags.any()


def test_demo_speed_filter_removes_jump(video):
    pose, flags = demo_result(video, 10, RECIPE, _predictor(jump=10), FilterSettings(max_speed=20), tail_chain=False)
    assert pose.xy[11] == pytest.approx((120, 160))
    assert flags[11]


def test_demo_filters_near_video_start(video):
    pose, _ = demo_result(video, 2, RECIPE, _predictor(jump=2), FilterSettings(max_speed=20), tail_chain=False)
    assert pose.xy[11] == pytest.approx((104, 160))


def test_demo_filters_near_video_end(video):
    pose, _ = demo_result(video, 23, RECIPE, _predictor(jump=23), FilterSettings(max_speed=20), tail_chain=False)
    assert pose.xy[11] == pytest.approx((146, 160))


def test_demo_time_filter_predicts_window(video):
    fake = _predictor()
    demo_result(video, 12, RECIPE, fake, FilterSettings(max_speed=20), tail_chain=False)
    assert _frames_predicted(fake) == len(demo_frames(12, N)) == 25


def test_demo_cutoff_only_predicts_one_frame(video):
    fake = _predictor()
    demo_result(video, 12, RECIPE, fake, DEFAULT_FILTERS, tail_chain=False)
    assert _frames_predicted(fake) == 1


def test_demo_flags_low_likelihood(video):
    pose, flags = demo_result(video, 12, RECIPE, _predictor(likelihood=0.5), DEFAULT_FILTERS, tail_chain=False)
    assert flags.shape == (12,) and flags.all() and np.isfinite(pose.xy).all()


def test_demo_run_equals_demo_result_pose(video):
    settings = FilterSettings(max_speed=20)
    run = demo_run(video, 10, RECIPE, _predictor(jump=10), settings, tail_chain=False)
    result = demo_result(video, 10, RECIPE, _predictor(jump=10), settings, tail_chain=False)[0]
    assert np.allclose(run.xy, result.xy)
