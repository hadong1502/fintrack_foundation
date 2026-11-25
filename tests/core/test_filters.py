"""Time filters on pose tracks (ticket #7, Task 1): cut-off, speed limit with re-anchoring, gap fill."""

from __future__ import annotations

import numpy as np
import pytest

from fintrack.core import DEFAULT_FILTERS, FilterSettings, PoseTrack, apply_filters


def _track(T: int = 11) -> PoseTrack:
    t = np.arange(T)
    xy = np.zeros((T, 12, 2))
    for k in range(12):
        xy[:, k, 0] = 100 + 2 * t
        xy[:, k, 1] = 50 + 10 * k
    return PoseTrack(frames=t.copy(), xy=xy, likelihood=np.full((T, 12), 0.9))


def _jump(tr: PoseTrack, t: int = 5, k: int = 11) -> PoseTrack:
    tr.xy[t, k] = (600, 600)
    return tr


def test_everything_off_is_identity():
    tr = _track()
    tr.xy[2, 1] = np.nan
    tr.likelihood[2, 1] = np.nan
    r = apply_filters(tr, FilterSettings())
    np.testing.assert_array_equal(r.track.xy, tr.xy)
    np.testing.assert_array_equal(r.track.likelihood, tr.likelihood)
    assert not r.flags.any()
    assert r.flags.shape == (11, 12)
    assert r.flags.dtype == bool


@pytest.mark.parametrize(
    "settings",
    [
        FilterSettings(),
        FilterSettings(likelihood_cutoff=0.6),
        FilterSettings(likelihood_cutoff=0.6, cutoff_action="remove", max_speed=20, max_gap=5),
    ],
)
def test_frames_and_length_preserved(settings):
    base = _track()
    tr = PoseTrack(frames=np.arange(11) * 3 + 7, xy=base.xy, likelihood=base.likelihood)
    r = apply_filters(tr, settings)
    np.testing.assert_array_equal(r.track.frames, tr.frames)
    assert r.track.xy.shape == (11, 12, 2)


def test_input_not_modified():
    tr = _jump(_track())
    tr.likelihood[3, 4] = 0.5
    before = (tr.frames.copy(), tr.xy.copy(), tr.likelihood.copy())
    apply_filters(tr, FilterSettings(likelihood_cutoff=0.6, cutoff_action="remove", max_speed=20, max_gap=5))
    np.testing.assert_array_equal(tr.frames, before[0])
    np.testing.assert_array_equal(tr.xy, before[1])
    np.testing.assert_array_equal(tr.likelihood, before[2])


def test_cutoff_flags_low_points_keeps_positions():
    tr = _track()
    tr.likelihood[3, 4] = 0.5
    r = apply_filters(tr, FilterSettings(likelihood_cutoff=0.6, cutoff_action="flag"))
    np.testing.assert_array_equal(r.track.xy, tr.xy)
    assert r.flags[3, 4]
    assert r.flags.sum() == 1


def test_cutoff_remove_sets_nan():
    tr = _track()
    tr.likelihood[3, 4] = 0.5
    r = apply_filters(tr, FilterSettings(likelihood_cutoff=0.6, cutoff_action="remove"))
    assert np.isnan(r.track.xy[3, 4]).all()
    assert np.isnan(r.track.likelihood[3, 4])
    assert r.flags[3, 4]


def test_cutoff_is_strict():
    tr = _track()
    tr.likelihood[3, 4] = 0.6
    r = apply_filters(tr, FilterSettings(likelihood_cutoff=0.6))
    assert not r.flags[3, 4]


def test_cutoff_ignores_missing_points():
    tr = _track()
    tr.xy[2, 1] = np.nan
    tr.likelihood[2, 1] = np.nan
    r = apply_filters(tr, FilterSettings(likelihood_cutoff=0.6))
    assert not r.flags[2, 1]


def test_single_frame_jump_removed_and_filled():
    tr = _jump(_track())
    r = apply_filters(tr, FilterSettings(max_speed=20, max_gap=5))
    # neighbours at t=4 and t=6 are (108, 160) and (112, 160): linear midpoint
    assert r.track.xy[5, 11] == pytest.approx((110.0, 160.0))
    assert r.track.likelihood[5, 11] == 0.0
    assert r.flags[5, 11]
    assert r.flags.sum() == 1


def test_real_fast_motion_kept():
    tr = _track()
    tr.xy[:, 0, 0] = 100 + 15 * np.arange(11)
    r = apply_filters(tr, FilterSettings(max_speed=20))
    np.testing.assert_array_equal(r.track.xy, tr.xy)
    assert not r.flags.any()


def test_speed_uses_frame_gap_across_missing_points():
    tr = _track(5)
    tr.xy[0, 0] = (100, 0)
    tr.xy[1, 0] = np.nan
    tr.likelihood[1, 0] = np.nan
    tr.xy[2, 0] = (130, 0)  # 30 px over 2 frames = 15 px/frame
    r = apply_filters(tr, FilterSettings(max_speed=20, max_gap=0))
    assert r.track.xy[2, 0] == pytest.approx((130, 0))
    assert not r.flags[2, 0]


def test_jump_removed_without_fill_when_max_gap_zero():
    tr = _jump(_track())
    r = apply_filters(tr, FilterSettings(max_speed=20, max_gap=0))
    assert np.isnan(r.track.xy[5, 11]).all()
    assert r.flags[5, 11]


def test_sustained_move_is_kept():
    tr = _track()
    tr.xy[3:, 11] = (600, 600)
    r = apply_filters(tr, FilterSettings(max_speed=20))
    np.testing.assert_array_equal(r.track.xy, tr.xy)
    assert not r.flags.any()


def test_bad_first_frame_does_not_remove_the_track():
    tr = _jump(_track(), t=0)
    r = apply_filters(tr, FilterSettings(max_speed=20))
    assert np.isfinite(r.track.xy[1:, 11]).all()
    np.testing.assert_array_equal(r.track.xy[1:, 11], tr.xy[1:, 11])


def test_gap_longer_than_max_gap_not_filled():
    tr = _track()
    tr.xy[2:8, 0] = np.nan
    tr.likelihood[2:8, 0] = np.nan
    r = apply_filters(tr, FilterSettings(max_speed=20, max_gap=5))
    assert np.isnan(r.track.xy[2:8, 0]).all()


def test_gap_at_track_edge_not_filled():
    tr = _track()
    tr.xy[0:2, 0] = np.nan
    tr.likelihood[0:2, 0] = np.nan
    r = apply_filters(tr, FilterSettings(max_speed=20, max_gap=5))
    assert np.isnan(r.track.xy[0:2, 0]).all()


def test_removed_low_points_filled_when_speed_on():
    tr = _track()
    tr.likelihood[5, 2] = 0.5
    r = apply_filters(tr, FilterSettings(likelihood_cutoff=0.6, cutoff_action="remove", max_speed=20))
    assert r.track.xy[5, 2] == pytest.approx(tr.xy[5, 2])
    assert r.track.likelihood[5, 2] == 0.0
    assert r.flags[5, 2]


def test_no_gap_fill_without_speed_limit():
    tr = _track()
    tr.likelihood[5, 2] = 0.5
    r = apply_filters(tr, FilterSettings(likelihood_cutoff=0.6, cutoff_action="remove"))
    assert np.isnan(r.track.xy[5, 2]).all()


@pytest.mark.parametrize(
    "settings",
    [
        FilterSettings(cutoff_action="drop"),
        FilterSettings(likelihood_cutoff=1.5),
        FilterSettings(max_speed=0),
        FilterSettings(max_gap=-1),
    ],
)
def test_invalid_settings_raise(settings):
    with pytest.raises(ValueError):
        apply_filters(_track(), settings)


def test_default_filters():
    assert DEFAULT_FILTERS == FilterSettings(likelihood_cutoff=0.6, cutoff_action="flag", max_speed=None, max_gap=5)


def test_filter_constants_exported():
    from fintrack.core import DEFAULT_MAX_SPEED, SPEED_REANCHOR

    assert (DEFAULT_MAX_SPEED, SPEED_REANCHOR) == (50.0, 5)
