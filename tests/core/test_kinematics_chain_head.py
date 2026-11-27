"""Acceptance tests for ticket #23 (kinematics library), task 1: p_t[-1], the head end of the body chain, part of #16.
p_t[-1] is the POINT p_sb - v_inv; any row using it depends on v_inv. Expected values are worked by hand from the
synthetic tracks in tests/kinematics_eval_helpers.py. Angle tolerance 1e-9 deg: float precision of atan2 on exact
literals."""

from __future__ import annotations

import numpy as np

from fintrack.core.kinematics import Definition, VariableSet, check_variable_set
from fintrack.core.kinematics.language import parse_definition
from fintrack.core.kinematics.evaluate import evaluate
from kinematics_eval_helpers import bent_fish, make_track, straight_fish, vs

PHI = "phi[i] = angle(p_t[i-1] - p_t[i-2], p_t[i] - p_t[i-1]) for i = 1..9"
THETA = "theta[i] = angle(v_inv, p_t[i] - p_sb) for i = 1..9"
GAMMA = "gamma[i] = angle(v_inv, p_t[i] - p_t[i-1]) for i = 1..9"
TOL = 1e-9


def _with_frame(*frame_rows: str) -> tuple[Definition, ...]:
    """Default set with the named pinned frame rows replaced, in place."""
    defs = list(VariableSet.default().definitions)
    for text in frame_rows:
        name = text.split("=")[0].strip()
        for k, d in enumerate(defs):
            if d.text.split("=")[0].strip() == name:
                defs[k] = Definition(text, pinned=True)
    return tuple(defs)


def _set(defs: tuple[Definition, ...], *rows: str) -> VariableSet:
    return VariableSet(defs + tuple(Definition(r) for r in rows))


def _out_of_range(text: str):
    return check_variable_set(vs(text))[-1]


def test_literal_minus_one_parses():
    ref = parse_definition("h = p_t[-1]").expr
    assert (ref.index.var, ref.index.offset) == (None, -1)


def test_head_point_is_eye_midpoint_in_default_frame():
    ev = evaluate(vs("h = dist(p_t[-1], mid(p_eyeL, p_eyeR))"), straight_fish(), 800.0)
    assert np.all(ev.traces["h"] == 0.0)


def test_phi_family_is_one_row():
    check = check_variable_set(vs(PHI))[-1]
    assert (check.ok, check.members) == (True, tuple(range(1, 10)))


def test_phi_family_only_bends_at_the_bent_joint():
    ev = evaluate(vs(PHI), bent_fish(30.0, at=6), 800.0)
    expected = {i: (30.0 if i == 6 else 0.0) for i in range(1, 10)}
    assert all(np.allclose(ev.traces[f"phi_{i}"], v, atol=TOL) for i, v in expected.items())


def test_phi1_equals_theta1_and_gamma1():
    ev = evaluate(vs(THETA, GAMMA, PHI), bent_fish(30.0, at=1), 800.0)
    got = (ev.traces["phi_1"], ev.traces["theta_1"], ev.traces["gamma_1"])
    assert all(np.allclose(g, 30.0, atol=TOL) for g in got)


def test_phi1_follows_redefined_v_inv():
    defs = _with_frame("v_ref = p_eyeL - p_sb")
    ev = evaluate(_set(defs, "a1 = angle(v_inv, p_t1 - p_sb)", PHI), straight_fish(), 800.0)
    assert np.allclose(ev.traces["phi_1"], ev.traces["a1"], atol=TOL) and np.all(np.abs(ev.traces["phi_1"]) > 1.0)


def test_uses_v_inv_error_is_reported():
    defs = _with_frame("v_inv = -v_ref + 1")
    check = check_variable_set(_set(defs, PHI))[-1]
    assert (check.ok, check.message) == (False, "Uses 'v_inv', which has an error.")


def test_uses_v_inv_error_span_covers_a_head_end_reference():
    defs = _with_frame("v_inv = -v_ref + 1")
    check = check_variable_set(_set(defs, PHI))[-1]
    assert check.message == "Uses 'v_inv', which has an error."  # the span only matters for this message
    assert check.span is not None and PHI[check.span[0] : check.span[1]].startswith("p_t[")


def test_v_inv_using_head_point_is_circular():
    defs = _with_frame("v_inv = p_sb - p_t[-1]")
    check = check_variable_set(_set(defs))[2]
    assert check.message.startswith("Circular definition:")


def test_out_of_range_message_below():
    assert _out_of_range("x = p_t[-2]").message == (
        "p_t[-2] doesn't exist: the body chain goes from p_t[-1] (p_sb - v_inv, the head end) to p_t[9]."
    )


def test_out_of_range_message_above():
    assert _out_of_range("x = p_t[10]").message == (
        "p_t[10] doesn't exist: the body chain goes from p_t[-1] (p_sb - v_inv, the head end) to p_t[9]."
    )


def _eyes_on_swim_bladder():
    pts = {"p_eyeL": [100.0, 100.0], "p_eyeR": [100.0, 100.0], "p_sb": [100.0, 100.0]}
    for k in range(1, 10):
        pts[f"p_t{k}"] = [100.0, 100.0 + 10 * k]
    return make_track({n: np.array(v) for n, v in pts.items()}, 5)


def test_zero_v_inv_gives_nan_for_phi1():
    ev = evaluate(vs(PHI), _eyes_on_swim_bladder(), 800.0)
    assert np.all(np.isnan(ev.traces["phi_1"]))


def test_zero_v_inv_leaves_phi2_onward_finite():
    ev = evaluate(vs(PHI), _eyes_on_swim_bladder(), 800.0)
    assert all(np.all(np.isfinite(ev.traces[f"phi_{i}"])) for i in range(2, 10))


def test_head_point_geometry_label():
    ev = evaluate(vs("a = angle(p_t[0] - p_t[-1], p_t1 - p_sb)"), straight_fish(), 800.0, geometry_frames=(0,))
    assert any(it.kind == "point" and it.label == "p_t[-1]" for it in ev.geometry["a"])
