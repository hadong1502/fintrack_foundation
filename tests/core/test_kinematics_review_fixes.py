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


# --- item 5: rows that check clean never crash evaluate() -------------------------------------------------------

import itertools  # noqa: E402

import pytest  # noqa: E402
from kinematics_eval_helpers import straight_fish  # noqa: E402

from fintrack.core.kinematics import Definition, VariableSet, check_variable_set  # noqa: E402
from fintrack.core.kinematics.checker import FUNCTIONS  # noqa: E402
from fintrack.core.kinematics.types import KEYPOINT_NAMES as _KP  # noqa: E402

EXPORT_COLUMNS = ("frame", "time_ms", "in_window", "file", "source_pose_file")
HEAD_ERROR = "p_t[-1] needs v_inv to be a vector."


def _checks(*rows: str):
    return {c.name: c for c in check_variable_set(vs(*rows))}


def _pinned(*texts: str) -> VariableSet:
    return VariableSet(tuple(Definition(t, pinned=True) for t in texts))


@pytest.mark.parametrize("name", ["angle", "smooth", "tmax"])
def test_reference_to_a_row_named_like_a_function_reports_the_error(name):
    checks = _checks(f"{name} = 5", f"x = {name} * 2")
    assert not checks["x"].ok and checks["x"].message == f"Uses '{name}', which has an error."


def test_reference_to_a_row_named_p_t_is_an_error():
    checks = _checks("p_t = p_sb", "x = p_t")
    assert not checks["x"].ok and "p_t" in checks["x"].message


def test_reference_to_a_row_named_like_a_keypoint_still_means_the_keypoint():
    ev = evaluate(vs("p_sb = p_t1", "x = along(p_sb, v_inv)"), straight_fish(), 100.0)
    assert np.allclose(ev.traces["x"], 0.0)


@pytest.mark.parametrize("pinned_v_inv", ["v_inv = (", "w = -v_ref"], ids=["unparsable", "renamed"])
def test_p_t_minus_one_without_a_v_inv_row_is_an_error(pinned_v_inv):
    defs = _pinned("origin = p_sb", "v_ref = mid(p_eyeL, p_eyeR) - p_sb", pinned_v_inv).definitions
    checks = check_variable_set(VariableSet(defs + (Definition("h = p_t[-1]"),)))
    head = checks[-1]
    assert not head.ok and head.message == HEAD_ERROR


@pytest.mark.parametrize("pinned_v_inv", ["v_inv = 5", "v_inv = p_sb", "v_inv = len(v_ref)"])
def test_p_t_minus_one_with_a_pinned_v_inv_of_the_wrong_type_reports_the_v_inv_error(pinned_v_inv):
    # The pinned row itself fails ("v_inv must be a vector."); #23's acceptance tests word its users this way.
    defs = _pinned("origin = p_sb", "v_ref = mid(p_eyeL, p_eyeR) - p_sb", pinned_v_inv).definitions
    checks = check_variable_set(VariableSet(defs + (Definition("h = p_t[-1]"),)))
    assert not checks[-1].ok and checks[-1].message == "Uses 'v_inv', which has an error."


def test_p_t_minus_one_with_a_user_row_named_v_inv_that_is_a_number_is_an_error():
    defs = _pinned("origin = p_sb", "v_ref = mid(p_eyeL, p_eyeR) - p_sb", "w = -v_ref").definitions
    rows = (Definition("v_inv = 5"), Definition("phi[i] = angle(p_t[i-1] - p_t[i-2], p_t[i] - p_t[i-1]) for i = 1..9"))
    checks = check_variable_set(VariableSet(defs + rows))
    assert not checks[-1].ok and checks[-1].message == HEAD_ERROR


def test_p_t_minus_one_with_the_default_v_inv_is_fine():
    assert _checks("h = p_t[-1]")["h"].ok


_RESERVED = tuple(_KP) + ("p_t",) + tuple(FUNCTIONS) + EXPORT_COLUMNS
_VALUES = ("5", "p_sb", "p_t1 - p_sb", "angle(v_inv, v_ref)")
_USERS = ("x = {n} * 2", "x = {n}", "x = len({n})", "x = dist({n}, p_sb)", "x = angle({n}, v_ref)", "x = {n}[3]",
          "x = tmax({n})", "x = smooth({n})")


def test_sweep_reserved_name_rows_and_their_users_never_crash_evaluate():
    track = straight_fish()
    crashes = []
    for n, value, user in itertools.product(_RESERVED, _VALUES, _USERS):
        for rows in ((f"{n} = {value}", user.format(n=n)), (user.format(n=n), f"{n} = {value}")):
            try:
                evaluate(vs(*rows), track, 100.0)
            except Exception as error:  # noqa: BLE001
                crashes.append((rows, repr(error)))
    assert crashes == []


_V_INV_ROWS = ("v_inv = (", "w = -v_ref", "v_inv = 5", "v_inv = p_sb", "v_inv[i] = p_t[i] - p_sb for i = 1..9",
               "v_inv = -v_ref")
_EXTRA_V_INV = ((), ("v_inv = 5",), ("v_inv = p_t1 - p_sb",), ("v_inv = (",))
_HEAD_USERS = ("h = p_t[-1]", "phi[i] = angle(p_t[i-1] - p_t[i-2], p_t[i] - p_t[i-1]) for i = 1..9",
               "q = dist(p_t[-1], p_sb)", "g[i] = p_t[i] for i = -1..2")


def test_sweep_broken_renamed_or_number_v_inv_with_p_t_minus_one_never_crashes_evaluate():
    track = straight_fish()
    crashes = []
    for pinned, extra, user in itertools.product(_V_INV_ROWS, _EXTRA_V_INV, _HEAD_USERS):
        defs = _pinned("origin = p_sb", "v_ref = mid(p_eyeL, p_eyeR) - p_sb", pinned).definitions
        variable_set = VariableSet(defs + tuple(Definition(t) for t in (*extra, user)))
        try:
            evaluate(variable_set, track, 100.0)
        except Exception as error:  # noqa: BLE001
            crashes.append((pinned, extra, user, repr(error)))
    assert crashes == []


# --- item 8: export column names are reserved ---------------------------------------------------------------------


@pytest.mark.parametrize("name", EXPORT_COLUMNS)
def test_export_column_names_are_rejected(name):
    check = _checks(f"{name} = len(v_ref)")[name]
    assert not check.ok and check.message == f"'{name}' is an export column name."
