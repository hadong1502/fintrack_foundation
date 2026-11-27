"""Acceptance tests for ticket #21 task 2 (time functions and window summaries), part of #16: smooth, vel, unwrap,
tmax/tmin/tmean/tabsmax/tvalue over a frame window, and the speed of the reference set (#16 user stories on
kinematics over time and responsiveness). Expected values are worked by hand from the ramp/rotation tracks (x = 60 +
values; a = the given angles); smooth is checked against pandas rolling(n, center=True, min_periods=1).mean() as
the reference. Tolerances: np.allclose defaults for values, atol 1e-12 for smooth vs pandas (same float64 mean),
atol 1e-9 where stated (trig on angles). Speed bound: best of three under 1.0 s for 20000 frames."""

from __future__ import annotations

import math
import time
import warnings

import numpy as np
import pandas as pd
import pytest
from kinematics_eval_helpers import FAMILY, bent_fish, ramp_track, rot_track, straight_fish, vs

from fintrack.core.kinematics import KEYPOINT_NAMES, ValueType, evaluate

X = "x = along(p_t6, v_inv)"


def _timed(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def test_vel_of_linear_ramp_is_slope_times_fps():
    ev = evaluate(vs(X, "vx = vel(x)"), ramp_track(2.0 * np.arange(6)), 100.0)
    assert np.allclose(ev.traces["vx"], 200.0) and ev.units["vx"] == "px/s"


@pytest.mark.parametrize("row,n", [("s = smooth(x)", 5), ("s = smooth(x, 4)", 4), ("s = smooth(x, 1)", 1)])
def test_smooth_matches_centred_rolling_mean(row, n):
    vals = np.random.default_rng(0).normal(size=40)
    vals[[3, 10, 11]] = np.nan
    ev = evaluate(vs(X, row), ramp_track(vals), 100.0)
    expected = pd.Series(60.0 + vals).rolling(n, center=True, min_periods=1).mean().to_numpy()
    expected[np.isnan(vals)] = np.nan  # review decision (option A): a frame with missing input stays empty
    np.testing.assert_allclose(ev.traces["s"], expected, rtol=0, atol=1e-12, equal_nan=True)


def test_smooth_leaves_windows_without_data_missing():
    vals = np.arange(10.0)
    vals[2:7] = np.nan
    s = evaluate(vs(X, "s = smooth(x, 3)"), ramp_track(vals), 100.0).traces["s"]
    assert np.isnan(s[2:7]).all() and np.isfinite(s[[1, 7]]).all()  # option A: missing input frames stay empty


def test_angles_crossing_180_are_unwrapped_by_smooth_vel_and_unwrap():
    ev = evaluate(
        vs("a = angle(v_inv, p_t6 - p_sb)", "u = unwrap(a)", "w = vel(a)", "s = smooth(a, 3)"),
        rot_track([170, 175, 180, -175, -170]),
        100.0,
    )
    assert np.allclose(ev.traces["u"], [170, 175, 180, 185, 190])
    assert np.allclose(ev.traces["w"], 500.0) and ev.units["w"] == "deg/s"
    wrapped_diff = (ev.traces["s"] - np.array([172.5, 175, 180, -175, -172.5]) + 180) % 360 - 180
    assert np.allclose(wrapped_diff, 0.0, atol=1e-9)
    assert np.all((ev.traces["s"] > -180) & (ev.traces["s"] <= 180))


def test_unwrap_skips_missing_frames():
    tr = rot_track([170, 175, 180, -175, -170])
    tr.xy[2, KEYPOINT_NAMES.index("p_t6")] = np.nan
    u = evaluate(vs("a = angle(v_inv, p_t6 - p_sb)", "u = unwrap(a)"), tr, 100.0).traces["u"]
    np.testing.assert_allclose(u, [170, 175, np.nan, 185, 190], atol=1e-9, equal_nan=True)


def test_summaries_respect_window_and_skip_missing():
    vals = 2.0 * np.arange(10) - 73.0
    vals[3] = np.nan  # x = 60 + vals = 2t - 13
    rows = (X, "hi = tmax(x)", "lo = tmin(x)", "av = tmean(x)", "pk = tabsmax(x)", "v4 = tvalue(x, 4)",
            "v9 = tvalue(x, 9)")
    ev = evaluate(vs(*rows), ramp_track(vals), 100.0, window=(2, 6))
    x = 2.0 * np.arange(10) - 13.0
    assert ev.summaries["hi"] == x[6] and ev.summaries["lo"] == x[2]
    assert math.isclose(ev.summaries["av"], np.mean(x[[2, 4, 5, 6]]))
    assert ev.summaries["pk"] == -9.0 and ev.summaries["v4"] == x[4] and math.isnan(ev.summaries["v9"])
    assert "hi" not in ev.traces and ev.value_types["hi"] is ValueType.SUMMARY and ev.units["hi"] == "px"
    whole = evaluate(vs(*rows), ramp_track(vals), 100.0)
    assert whole.summaries["hi"] == x[9] and whole.summaries["v9"] == x[9]


def test_summary_of_empty_window_is_missing_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ev = evaluate(vs(X, "hi = tmax(x)", "av = tmean(x)", "pk = tabsmax(x)"), ramp_track(np.arange(5.0)),
                      100.0, window=(100, 200))
    assert all(math.isnan(v) for v in ev.summaries.values())
    part = evaluate(vs(X, "hi = tmax(x)"), ramp_track(np.arange(5.0)), 100.0, window=(3, 200))
    assert part.summaries["hi"] == 64.0


def test_summaries_inside_per_frame_formulas_and_families():
    ev = evaluate(vs(X, "c = x - tmean(x)", "r = tmax(x) / tmin(x)", FAMILY,
                     "pk[i] = tabsmax(theta[i]) for i = 1..9"), ramp_track(np.arange(5.0)), 100.0)
    assert np.allclose(ev.traces["c"], np.arange(5.0) - 2.0)
    assert math.isclose(ev.summaries["r"], 64.0 / 60.0)
    assert [k for k in ev.summaries if k.startswith("pk_")] == [f"pk_{i}" for i in range(1, 10)]


@pytest.mark.parametrize("T", [0, 1, 2])
def test_short_tracks(T):
    ev = evaluate(vs(X, "vx = vel(x)", "s = smooth(x)", "hi = tmax(x)"), ramp_track(np.arange(float(T))), 100.0)
    assert ev.traces["vx"].shape == (T,) and ev.traces["s"].shape == (T,)
    if T < 2:
        assert np.isnan(ev.traces["vx"]).all()
    if T == 0:
        assert math.isnan(ev.summaries["hi"])
    if T == 1:
        assert ev.traces["s"][0] == 60.0
    if T == 2:
        assert np.allclose(ev.traces["s"], [60.5, 60.5]) and np.allclose(ev.traces["vx"], [100.0, 100.0])


REFERENCE_SET = (FAMILY, "gamma[i] = angle(v_inv, p_t[i] - p_t[i-1]) for i = 1..9",
                 "phi[i] = angle(p_t[i-1] - p_t[i-2], p_t[i] - p_t[i-1]) for i = 2..9",
                 "P[i] = sum(phi[2..i]) for i = 2..9", "D[i] = lateral(p_t[i], v_inv) for i = 1..9",
                 "w[i] = vel(smooth(theta[i], 5)) for i = 1..9", "pk = tabsmax(theta[9])")


def test_reference_set_on_20000_frames_under_one_second():
    T = 20000
    t = np.arange(T)
    tr = bent_fish(0.0, T=T)  # then wiggle the tail: every tail point gets x += 8*sin(t/40)*k/9
    for k in range(1, 10):
        tr.xy[:, KEYPOINT_NAMES.index(f"p_t{k}"), 0] += 8 * np.sin(t / 40) * k / 9
    best = min(_timed(lambda: evaluate(vs(*REFERENCE_SET), tr, 800.0, geometry_frames=())) for _ in range(3))
    assert best < 1.0
    ev = evaluate(vs(*REFERENCE_SET), tr, 800.0, geometry_frames=())
    assert all(v.shape == (T,) for v in ev.traces.values())
