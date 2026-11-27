"""Acceptance tests for ticket #20 (formula language), task 2: type and unit checker, part of #16.
Spans are [start, end) character offsets into the definition text."""

from __future__ import annotations

import pytest

from fintrack.core.kinematics.checker import Symbol, check_row
from fintrack.core.kinematics.language import FormulaError, parse_definition
from fintrack.core.kinematics.types import ValueType

POINT, VECTOR, NUMBER, ANGLE, SUMMARY = (
    ValueType.POINT,
    ValueType.VECTOR,
    ValueType.NUMBER,
    ValueType.ANGLE,
    ValueType.SUMMARY,
)
NINE = tuple(range(1, 10))

FRAME = {
    "origin": Symbol(POINT, "px"),
    "v_ref": Symbol(VECTOR, "px"),
    "v_inv": Symbol(VECTOR, "px"),
}
THETA = {"theta": Symbol(ANGLE, "deg", NINE)}
PHI = {"phi": Symbol(ANGLE, "deg", NINE)}


def _check(text: str, **extra: Symbol):
    return check_row(parse_definition(text), {**FRAME, **extra})


def _error(text: str, **extra: Symbol) -> FormulaError:
    row = parse_definition(text)
    with pytest.raises(FormulaError) as info:
        check_row(row, {**FRAME, **extra})
    return info.value


# --- successful checks -------------------------------------------------------------------------------------


def test_angle_of_two_vectors_is_angle_in_degrees():
    result = _check("theta6 = angle(v_inv, p_t6 - p_sb)")
    assert (result.value_type, result.unit) == (ANGLE, "deg")


def test_angle_row_depends_only_on_variables_not_keypoints():
    assert _check("theta6 = angle(v_inv, p_t6 - p_sb)").deps == frozenset({"v_inv"})


def test_single_variable_row_has_no_members():
    assert _check("theta6 = angle(v_inv, p_t6 - p_sb)").members == ()


def test_family_row_has_members():
    assert _check("theta[i] = angle(v_inv, p_t[i] - p_sb) for i = 1..9").members == NINE


def test_family_row_type_is_angle():
    assert _check("theta[i] = angle(v_inv, p_t[i] - p_sb) for i = 1..9").value_type is ANGLE


def test_p_t_zero_is_swim_bladder():
    assert _check("g[i] = angle(v_inv, p_t[i] - p_t[i-1]) for i = 1..9").value_type is ANGLE


def test_point_minus_point_node_is_vector_in_px():
    row = parse_definition("x = p_t6 - p_sb")
    assert check_row(row, FRAME).node_types[row.expr] == (VECTOR, "px")


def test_lateral_over_length_is_unitless():
    result = _check("D[i] = lateral(p_t[i], v_inv) / L for i = 1..9", L=Symbol(NUMBER, "px"))
    assert (result.value_type, result.unit) == (NUMBER, "1")


def test_velocity_of_smoothed_angle_is_degrees_per_second():
    result = _check("w[i] = vel(smooth(theta[i], 5)) for i = 1..9", **THETA)
    assert (result.value_type, result.unit) == (NUMBER, "deg/s")


def test_sum_over_range_with_family_variable_is_angle_family():
    result = _check("Phi[i] = sum(phi[1..i]) for i = 1..9", **PHI)
    assert (result.value_type, result.members) == (ANGLE, NINE)


def test_sum_over_fixed_range_is_angle_in_degrees():
    result = _check("Phi_tot = sum(phi[2..9])", **PHI)
    assert (result.value_type, result.unit) == (ANGLE, "deg")


def test_tabsmax_is_summary_keeping_unit():
    result = _check("peak = tabsmax(theta[9])", **THETA)
    assert (result.value_type, result.unit) == (SUMMARY, "deg")


def test_trace_minus_summary_is_angle_trace():
    result = _check("base = theta[9] - tmean(theta[9])", **THETA)
    assert (result.value_type, result.unit) == (ANGLE, "deg")


def test_smooth_point_keeps_point():
    assert _check("s = smooth(p_t6)").value_type is POINT


# --- errors: messages --------------------------------------------------------------------------------------


def test_error_point_plus_point():
    assert _error("x = p_t6 + p_sb").message == "can't add two points; did you mean mid(p_t6, p_sb) or p_t6 - p_sb?"


def test_error_angle_of_point():
    assert _error("x = angle(p_t6, v_inv)").message == "angle needs two vectors; p_t6 is a point"


def test_error_unknown_name_suggests_case_fix():
    assert _error("x = P_T6 - p_sb").message == "Unknown name 'P_T6'. Did you mean 'p_t6'?"


def test_error_wrong_argument_count():
    assert _error("x = angle(v_inv)").message == "angle needs 2 argument(s); got 1."


def test_error_family_without_member():
    assert _error("x = theta + 1", **THETA).message == (
        "theta is a family; pick a member like theta[1] or a range like theta[1..9]."
    )


def test_error_member_out_of_range_names_index_value():
    text = "phi[i] = angle(p_t[i] - p_t[i-1], p_t[i+1] - p_t[i]) for i = 1..9"
    assert _error(text).message == (
        "p_t[10] doesn't exist: the body chain goes from p_t[-1] (p_sb - v_inv, the head end) to p_t[9]. (when i = 9)"
    )


def test_error_range_outside_sum():
    assert _error("x = smooth(phi[1..3])", **PHI).message == (
        "A range like phi[1..3] can only go inside sum(...) or mean(...)."
    )


def test_error_mismatched_units():
    assert _error("x = theta[1] + dist(p_t1, p_t2)", **THETA).message == "can't add an angle (deg) and a number (px)"


def test_error_two_vectors_multiplied():
    assert _error("x = v_ref * v_inv").message == "can't multiply two vectors; use dot(u, v) or cross(u, v)"


def test_error_smooth_window_not_integer():
    assert _error("x = smooth(theta[1], 2.5)", **THETA).message == "smooth needs a whole number here."


def test_error_index_variable_without_family():
    assert _error("x = p_t[i]").message == "'i' only works in a row with 'for i = a..b'."


# --- errors: spans (hand-counted offsets) ------------------------------------------------------------------


def test_error_point_plus_point_span_covers_the_sum():
    assert _error("x = p_t6 + p_sb").span == (4, 15)


def test_error_angle_of_point_span_is_the_bad_argument():
    assert _error("x = angle(p_t6, v_inv)").span == (10, 14)


def test_error_unknown_name_span_is_the_name():
    assert _error("x = P_T6 - p_sb").span == (4, 8)


def test_error_wrong_argument_count_span_is_the_call():
    assert _error("x = angle(v_inv)").span == (4, 16)


def test_error_family_without_member_span_is_the_name():
    assert _error("x = theta + 1", **THETA).span == (4, 9)


def test_error_member_out_of_range_span_is_the_indexed_reference():
    text = "phi[i] = angle(p_t[i] - p_t[i-1], p_t[i+1] - p_t[i]) for i = 1..9"
    assert _error(text).span == (34, 42)


def test_error_range_outside_sum_span_is_the_range():
    assert _error("x = smooth(phi[1..3])", **PHI).span == (11, 20)


def test_error_mismatched_units_span_covers_the_sum():
    assert _error("x = theta[1] + dist(p_t1, p_t2)", **THETA).span == (4, 31)


def test_error_two_vectors_multiplied_span_covers_the_product():
    assert _error("x = v_ref * v_inv").span == (4, 17)


def test_error_smooth_window_not_integer_span_is_the_window():
    assert _error("x = smooth(theta[1], 2.5)", **THETA).span == (21, 24)
