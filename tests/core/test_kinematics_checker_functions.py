"""Inner-loop tests for task 2 (checker): function-table rows and arithmetic the acceptance tests don't cover."""

from __future__ import annotations

import pytest

from fintrack.core.kinematics.checker import FUNCTIONS, KEYPOINT_SYMBOLS, Symbol, check_row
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
SYMS = {
    "origin": Symbol(POINT, "px"),
    "v_ref": Symbol(VECTOR, "px"),
    "v_inv": Symbol(VECTOR, "px"),
    "L": Symbol(NUMBER, "px"),
    "theta": Symbol(ANGLE, "deg", NINE),
    "w": Symbol(NUMBER, "deg/s", NINE),
    "pk": Symbol(SUMMARY, "deg"),
}


def _t(text: str):
    r = check_row(parse_definition(text), SYMS)
    return (r.value_type, r.unit)


def _err(text: str) -> FormulaError:
    row = parse_definition(text)
    with pytest.raises(FormulaError) as info:
        check_row(row, SYMS)
    return info.value


@pytest.mark.parametrize(
    "text, expected",
    [
        ("x = mid(p_t1, p_t2, p_t3)", (POINT, "px")),
        ("x = dist(p_t1, v_ref)", (NUMBER, "px")),
        ("x = along(p_t1, v_ref)", (NUMBER, "px")),
        ("x = at(v_ref, p_t1)", (VECTOR, "px")),
        ("x = len(v_ref)", (NUMBER, "px")),
        ("x = dot(v_ref, v_inv)", (NUMBER, "px²")),
        ("x = cross(v_ref, v_inv)", (NUMBER, "px²")),
        ("x = perp(v_ref)", (VECTOR, "px")),
        ("x = unit(v_ref)", (VECTOR, "px")),
        ("x = abs(theta[1])", (ANGLE, "deg")),
        ("x = abs(pk)", (SUMMARY, "deg")),
        ("x = rad(theta[1])", (NUMBER, "rad")),
        ("x = rad(w[1])", (NUMBER, "rad/s")),
        ("x = rad(pk)", (SUMMARY, "rad")),
        ("x = unwrap(theta[1])", (ANGLE, "deg")),
        ("x = tvalue(theta[1], 10)", (SUMMARY, "deg")),
        ("x = tmax(w[2])", (SUMMARY, "deg/s")),
        ("x = mean(L, 2 * L)", (NUMBER, "px")),
        ("x = mean(theta[1], theta[2])", (ANGLE, "deg")),
        ("x = pk + pk", (SUMMARY, "deg")),
        ("x = theta[1] + pk", (ANGLE, "deg")),
        ("x = theta[1] + 5", (ANGLE, "deg")),
        ("x = -theta[1]", (ANGLE, "deg")),
        ("x = vel(L / L)", (NUMBER, "1/s")),
        ("x = theta[1] / L", (NUMBER, "")),
        ("x = 2 * L", (NUMBER, "px")),
        ("x = L / 2", (NUMBER, "px")),
        ("x = smooth(v_ref, 7)", (VECTOR, "px")),
    ],
)
def test_function_and_arithmetic_result(text, expected):
    assert _t(text) == expected


@pytest.mark.parametrize(
    "text, vt",
    [
        ("x = p_t1 - v_ref", POINT),
        ("x = p_t1 + v_ref", POINT),
        ("x = v_ref - v_inv", VECTOR),
        ("x = -v_ref", VECTOR),
        ("x = 2 * v_ref", VECTOR),
        ("x = v_ref * 2", VECTOR),
        ("x = v_ref / L", VECTOR),
    ],
)
def test_geometry_arithmetic(text, vt):
    assert _t(text)[0] is vt


def test_keypoints_and_functions_are_exposed():
    assert KEYPOINT_SYMBOLS["p_sb"] == Symbol(POINT, "px")
    assert "tvalue" in FUNCTIONS


def test_node_types_cover_every_node_once_per_family():
    row = parse_definition("a[i] = len(p_t[i] - p_sb) * 2 for i = 1..9")
    nt = check_row(row, SYMS).node_types
    assert nt[row.expr] == (NUMBER, "px") and len(nt) == 6


def test_deps_include_families_and_ranges():
    r = check_row(parse_definition("x = sum(theta[1..3]) + pk"), SYMS)
    assert r.deps == frozenset({"theta", "pk"})


@pytest.mark.parametrize(
    "text, message",
    [
        ("x = dist(p_t1, 3)", "dist needs two points, or a point and a vector; 3 is a number"),
        ("x = at(p_t1, v_ref)", "at needs a vector and a point; p_t1 is a point"),
        ("x = unwrap(L)", "unwrap needs an angle; L is a number"),
        ("x = rad(L)", "rad needs an angle or an angular velocity; L is a number (px)"),
        ("x = tmax(p_t1)", "tmax needs a number; p_t1 is a point"),
        ("x = tvalue(theta[1], -1)", "tvalue needs a whole number here."),
        ("x = smooth(theta[1], 2000)", "smooth needs a whole number here."),
        ("x = mid(p_t1)", "mid needs at least 2 argument(s); got 1."),
        ("x = angle(v_ref, v_inv, v_ref)", "angle needs 2 argument(s); got 3."),
        ("x = sum(theta[1], L)", "sum needs numbers of the same unit; L is a number (px) but the first is an angle (deg)."),
        ("x = foo(L)", "Unknown function 'foo'."),
        ("x = Theta[1]", "Unknown name 'Theta'. Did you mean 'theta'?"),
        ("x = theta[10]", "theta[10] doesn't exist: theta is defined for 1..9."),
        ("x = L[1]", "L is not a family, so it can't take [ ]."),
        ("x = p_t[10]", "p_t[10] doesn't exist: the body chain goes from p_t[-1] (p_sb - v_inv, the head end) to p_t[9]."),
        ("x = v_ref + 1", "can't add a vector and a number"),
        ("x = -p_t1", "can't negate a point"),
        ("x = v_ref * v_inv", "can't multiply two vectors; use dot(u, v) or cross(u, v)"),
    ],
)
def test_errors(text, message):
    assert _err(text).message == message


def test_family_member_error_names_family_value():
    assert _err("a[i] = theta[i+1] for i = 1..9").message.endswith("defined for 1..9. (when i = 9)")


def test_unknown_function_span_is_the_name():
    assert _err("x = foo(L)").span == (4, 7)
