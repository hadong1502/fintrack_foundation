"""Acceptance tests for ticket #21 task 1 (per-frame evaluation), part of #16: geometry functions, arithmetic,
families, missing values. Straight fish: p_sb (100, 100), p_t[k] = (100, 100 + 10k), so v_ref = (0, -20) and
v_inv = (0, 20), both starting at p_sb. Counter-clockwise on screen is positive (#16 user story 39).
Tolerance: np.allclose defaults (rtol 1e-5, atol 1e-8) for values; atol 1e-9 where stated: float64 arithmetic on
exact small coordinates. Expected values are worked by hand from the geometry, not from running code."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from kinematics_eval_helpers import FAMILY, bent_fish, straight_fish, vs

from fintrack.core.kinematics import KEYPOINT_NAMES, KinematicsError, ValueType, check_variable_set, evaluate

GAMMA = "gamma[i] = angle(v_inv, p_t[i] - p_t[i-1]) for i = 1..9"
PHI = "phi[i] = angle(p_t[i-1] - p_t[i-2], p_t[i] - p_t[i-1]) for i = 2..9"
D = "D[i] = lateral(p_t[i], v_inv) for i = 1..9"


def test_straight_fish_angles_and_lateral_are_zero():
    ev = evaluate(vs(FAMILY, GAMMA, D), straight_fish(), 100.0)
    for name in ("theta", "gamma", "D"):
        for i in range(1, 10):
            assert np.allclose(ev.traces[f"{name}_{i}"], 0.0, atol=1e-9)


def test_bend_gives_counter_clockwise_on_screen_positive_angle():
    ev = evaluate(vs(FAMILY, GAMMA), bent_fish(30.0), 100.0)
    assert np.allclose(ev.traces["gamma_6"], 30.0)
    assert np.allclose(ev.traces["gamma_9"], 30.0)
    assert np.allclose(ev.traces["gamma_5"], 0.0)
    expected = math.degrees(math.atan2(5.0, 50.0 + 10 * math.cos(math.radians(30))))
    assert np.allclose(ev.traces["theta_6"], expected)  # about 4.87 degrees, positive
    assert np.allclose(evaluate(vs(GAMMA), bent_fish(-30.0), 100.0).traces["gamma_6"], -30.0)


def test_point_beside_axis_gives_unsigned_dist_and_signed_lateral():
    rows = ("d = dist(p_t6, v_inv)", "l = lateral(p_t6, v_inv)", "a = along(p_t6, v_inv)")
    ev = evaluate(vs(*rows), bent_fish(30.0), 100.0)
    assert np.allclose(ev.traces["d"], 5.0)
    assert np.allclose(ev.traces["l"], 5.0)
    assert np.allclose(ev.traces["a"], 50.0 + 10 * math.cos(math.radians(30)))
    ev = evaluate(vs(*rows), bent_fish(-30.0), 100.0)
    assert np.allclose(ev.traces["d"], 5.0)
    assert np.allclose(ev.traces["l"], -5.0)


def test_angle_range_is_half_open_at_180():
    ev = evaluate(vs("a = angle(v_inv, v_ref)"), straight_fish(), 100.0)
    assert np.all(ev.traces["a"] == 180.0)


def test_vector_rules_and_functions():
    ev = evaluate(
        vs(
            "d = dist(p_sb + v_inv, p_t2)",
            "w = dist(p_t6, at(v_ref, p_t6))",
            "l = len(v_ref * 2)",
            "u = len(unit(v_ref))",
            "c = cross(v_inv, perp(v_inv))",
            "dt = dot(v_ref, v_inv)",
            "m = dist(mid(p_eyeL, p_eyeR), p_sb)",
            "r = rad(angle(v_inv, perp(v_inv)))",
            "n = abs(-3) + 2 * 4 / 8 - 1",
            "s = lateral(p_t6 + perp(v_inv), v_inv)",
        ),
        straight_fish(),
        100.0,
    )
    expect = {"d": 0.0, "w": 0.0, "l": 40.0, "u": 1.0, "c": 400.0, "dt": -400.0, "m": 20.0,
              "r": math.pi / 2, "n": 3.0, "s": 20.0}
    for k, v in expect.items():
        assert np.allclose(ev.traces[k], v), k


def test_families_sums_means_and_offsets():
    ev = evaluate(
        vs(FAMILY, GAMMA, PHI, "P[i] = sum(phi[2..i]) for i = 2..9", "g = mean(gamma[7..9])",
           "s = sum(theta[1], theta[2])"),
        bent_fish(30.0),
        100.0,
    )
    assert np.allclose(ev.traces["phi_6"], 30.0)
    assert np.allclose(ev.traces["phi_7"], 0.0)
    assert np.allclose(ev.traces["P_5"], 0.0)
    assert np.allclose(ev.traces["P_9"], 30.0)
    assert np.allclose(ev.traces["g"], 30.0)
    assert np.allclose(ev.traces["s"], ev.traces["theta_1"] + ev.traces["theta_2"])


def test_missing_keypoint_propagates_never_zero():
    tr = straight_fish()
    tr.xy[2, KEYPOINT_NAMES.index("p_t6")] = np.nan
    tr.xy[4, KEYPOINT_NAMES.index("p_eyeL")] = np.nan
    ev = evaluate(vs(FAMILY, "S = sum(theta[1..9])", "d = dist(p_t5, p_t7)"), tr, 100.0)
    assert np.isnan(ev.traces["theta_6"][2]) and ev.traces["theta_5"][2] == 0.0
    assert np.isnan(ev.traces["S"][[2, 4]]).all() and not np.isnan(ev.traces["S"][[0, 1, 3]]).any()
    assert all(np.isnan(ev.traces[f"theta_{i}"][4]) for i in range(1, 10))
    assert ev.traces["d"][2] == 20.0


def test_zero_length_vector_and_division_by_zero_are_missing():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ev = evaluate(
            vs("z = angle(v_inv, p_t[0] - p_sb)", "q = 1 / (len(v_ref) - 20)",
               "u = len(unit(p_sb - p_sb))", "x = lateral(p_t6, p_sb - p_sb)"),
            straight_fish(),
            100.0,
        )
    for k in ("z", "q", "u", "x"):
        assert np.isnan(ev.traces[k]).all(), k


def test_columns_types_units_and_order():
    v = vs("b = len(v_ref)", FAMILY, "pt = mid(p_t1, p_t2)", "k = 2")
    ev = evaluate(v, straight_fish(T=5), 100.0)
    assert list(ev.traces) == ["b"] + [f"theta_{i}" for i in range(1, 10)] + ["k"]
    assert ev.value_types["pt"] is ValueType.POINT and ev.value_types["v_ref"] is ValueType.VECTOR
    assert ev.value_types["theta_3"] is ValueType.ANGLE and ev.units["theta_3"] == "deg" and ev.units["b"] == "px"
    assert "pt" not in ev.traces and "origin" in ev.value_types
    assert np.array_equal(ev.traces["k"], np.full(5, 2.0))
    assert np.array_equal(ev.frames, np.arange(5)) and ev.checks == check_variable_set(v)
    assert all(ev.traces[c].shape == (5,) and ev.traces[c].dtype == np.float64 for c in ev.traces)


def test_rows_with_errors_are_skipped():
    v = vs("x = p_t6 + p_sb", "y = len(v_ref)", "z = x")
    ev = evaluate(v, straight_fish(), 100.0)
    assert list(ev.traces) == ["y"] and ev.checks == check_variable_set(v)


@pytest.mark.parametrize("fps", [0.0, -1.0, float("nan"), float("inf")])
def test_bad_fps_raises(fps):
    with pytest.raises(KinematicsError, match="fps must be a positive number"):
        evaluate(vs(), straight_fish(), fps)


def test_backwards_window_raises():
    with pytest.raises(KinematicsError, match="frame window must start before it ends"):
        evaluate(vs(), straight_fish(), 100.0, window=(4, 2))
