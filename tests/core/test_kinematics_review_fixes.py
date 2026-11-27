"""Regression tests for the #16 final-review fix pass (core): smooth keeps missing frames empty, unwrap/rad handling
in smooth and vel, and the other core fixes listed in .devflow/runs/iss-16-spec-review-fixes.md. Expected values are
worked by hand from literal tracks (kinematics_eval_helpers); tolerances are float64 round-off (atol 1e-9)."""

from __future__ import annotations

import math

import numpy as np
from kinematics_eval_helpers import KEYPOINT_NAMES, ramp_track, rot_track, vs

from fintrack.core.kinematics import evaluate

X = "x = along(p_t6, v_inv)"


# --- item 1: smooth keeps a frame with missing input empty ------------------------------------------------------


def test_smooth_frame_with_missing_input_stays_empty_and_neighbours_skip_it():
    vals = np.array([0.0, 3.0, np.nan, 6.0, 9.0, 12.0])
    s = evaluate(vs(X, "s = smooth(x, 3)"), ramp_track(vals), 100.0).traces["s"]
    # x = 60 + vals; frame 1 window {0, 1, 2(missing)} -> mean(60, 63); frame 3 window {2(missing), 3, 4} -> mean(66, 69)
    expected = [61.5, 61.5, np.nan, 67.5, 69.0, 70.5]
    np.testing.assert_allclose(s, expected, rtol=0, atol=1e-9, equal_nan=True)


def test_smooth_of_a_point_keeps_the_missing_frame_empty():
    tr = ramp_track(np.zeros(5))
    tr.xy[2, KEYPOINT_NAMES.index("p_t6")] = np.nan
    ev = evaluate(vs("q = smooth(p_t6, 3)", "qx = along(q, v_inv)"), tr, 100.0)
    assert np.isnan(ev.traces["qx"][2]) and np.isfinite(ev.traces["qx"][[0, 1, 3, 4]]).all()


def test_smooth_of_a_vector_keeps_the_missing_frame_empty():
    tr = ramp_track(np.zeros(5))
    tr.xy[2, KEYPOINT_NAMES.index("p_t6")] = np.nan
    ev = evaluate(vs("w = smooth(p_t6 - p_sb, 3)", "lw = len(w)"), tr, 100.0)
    assert np.isnan(ev.traces["lw"][2]) and np.allclose(ev.traces["lw"][[0, 1, 3, 4]], 60.0)


def test_smooth_of_an_angle_keeps_the_missing_frame_empty():
    tr = rot_track([10, 20, 30, 40, 50])
    tr.xy[2, KEYPOINT_NAMES.index("p_t6")] = np.nan
    s = evaluate(vs("a = angle(v_inv, p_t6 - p_sb)", "s = smooth(a, 3)"), tr, 100.0).traces["s"]
    np.testing.assert_allclose(s, [15, 15, np.nan, 45, 45], rtol=0, atol=1e-9, equal_nan=True)


# --- item 13: smooth(unwrap(a)) stays unwrapped; smooth/vel of rad(angle) unwrap with period 2*pi ----------------


def test_smooth_of_unwrap_returns_the_unwrapped_trace():
    ev = evaluate(
        vs("a = angle(v_inv, p_t6 - p_sb)", "s = smooth(unwrap(a), 3)"), rot_track([170, 175, 180, -175, -170]), 100.0
    )
    np.testing.assert_allclose(ev.traces["s"], [172.5, 175, 180, 185, 187.5], rtol=0, atol=1e-9)


def test_smooth_of_a_row_defined_as_unwrap_stays_unwrapped():
    ev = evaluate(
        vs("a = angle(v_inv, p_t6 - p_sb)", "u = unwrap(a)", "s = smooth(u, 3)"),
        rot_track([170, 175, 180, -175, -170]),
        100.0,
    )
    np.testing.assert_allclose(ev.traces["s"], [172.5, 175, 180, 185, 187.5], rtol=0, atol=1e-9)


def test_vel_of_rad_angle_unwraps_with_period_two_pi():
    ev = evaluate(vs("a = angle(v_inv, p_t6 - p_sb)", "w = vel(rad(a))"), rot_track([170, 175, 180, -175, -170]), 100.0)
    np.testing.assert_allclose(ev.traces["w"], math.radians(5.0) * 100.0, rtol=0, atol=1e-9)
    assert ev.units["w"] == "rad/s"


def test_smooth_of_rad_angle_unwraps_then_wraps_into_minus_pi_pi():
    ev = evaluate(
        vs("a = angle(v_inv, p_t6 - p_sb)", "s = smooth(rad(a), 3)"), rot_track([170, 175, 180, -175, -170]), 100.0
    )
    expected = np.radians([172.5, 175, 180, -175, -172.5])
    wrapped_diff = (ev.traces["s"] - expected + math.pi) % (2 * math.pi) - math.pi
    assert np.allclose(wrapped_diff, 0.0, atol=1e-9)
    assert np.all((ev.traces["s"] > -math.pi) & (ev.traces["s"] <= math.pi + 1e-12))


def test_smooth_of_rad_of_unwrap_stays_unwrapped():
    ev = evaluate(
        vs("a = angle(v_inv, p_t6 - p_sb)", "s = smooth(rad(unwrap(a)), 3)"),
        rot_track([170, 175, 180, -175, -170]),
        100.0,
    )
    np.testing.assert_allclose(ev.traces["s"], np.radians([172.5, 175, 180, 185, 187.5]), rtol=0, atol=1e-9)


def test_vel_keeps_the_missing_frame_empty_and_uses_the_nearest_data_beside_it():
    # Consequence of option A: vel(smooth(x)) next to a gap would otherwise be empty on both sides (stories 42/43
    # and the library's "missing keypoint leaves other frames finite" check).
    vals = np.array([0.0, 2.0, np.nan, 6.0, 8.0])
    w = evaluate(vs(X, "w = vel(x)"), ramp_track(vals), 100.0).traces["w"]
    np.testing.assert_allclose(w, [200.0, 200.0, np.nan, 200.0, 200.0], rtol=0, atol=1e-9, equal_nan=True)
