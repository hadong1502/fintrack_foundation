"""Acceptance tests for ticket #20 (formula language), task 3: whole-set compiler and the
.fintrack-vars file, part of #16. Spans are [start, end) character offsets into the definition text."""

from __future__ import annotations

import json
import time

import pytest

from fintrack.core.kinematics import (
    Definition,
    KinematicsError,
    ValueType,
    VariableSet,
    check_variable_set,
    compile_variable_set,
    load_variable_set,
    save_variable_set,
)

THETA_ROW = "theta[i] = angle(v_inv, p_t[i] - p_sb) for i = 1..9"


def _with(*texts: str) -> VariableSet:
    """The default frame plus the given unpinned rows."""
    return VariableSet(VariableSet.default().definitions + tuple(Definition(t) for t in texts))


def _check(*texts: str):
    return check_variable_set(_with(*texts))


def test_default_set_has_three_ok_rows():
    assert [c.ok for c in check_variable_set(VariableSet.default())] == [True, True, True]


def test_default_set_value_types():
    checks = check_variable_set(VariableSet.default())
    assert [c.value_type for c in checks] == [ValueType.POINT, ValueType.VECTOR, ValueType.VECTOR]


def test_default_set_units_are_pixels():
    assert [c.unit for c in check_variable_set(VariableSet.default())] == ["px", "px", "px"]


def test_default_set_names():
    assert [c.name for c in check_variable_set(VariableSet.default())] == ["origin", "v_ref", "v_inv"]


def test_rows_may_use_later_rows():
    checks = _check(
        "D[i] = lateral(p_t[i], v_inv) / L for i = 1..9",
        "L = dist(p_sb, p_t1) + dist(p_t1, p_t9)",
    )
    assert all(c.ok for c in checks)


def test_order_puts_dependencies_first():
    compiled = compile_variable_set(
        _with("D[i] = lateral(p_t[i], v_inv) / L for i = 1..9", "L = dist(p_sb, p_t1) + dist(p_t1, p_t9)")
    )
    assert compiled.order.index("L") < compiled.order.index("D")


def test_compiled_rows_hold_exactly_the_clean_rows():
    compiled = compile_variable_set(_with("a = p_t6 + p_sb", "b = 2"))
    assert set(compiled.rows) == {"origin", "v_ref", "v_inv", "b"}


def test_order_lists_exactly_the_clean_rows():
    compiled = compile_variable_set(_with("a = p_t6 + p_sb", "b = 2"))
    assert sorted(compiled.order) == ["b", "origin", "v_inv", "v_ref"]


def test_checks_keep_the_order_of_the_set():
    compiled = compile_variable_set(_with("b = a + 1", "a = 2"))
    assert [c.name for c in compiled.checks] == ["origin", "v_ref", "v_inv", "b", "a"]


def test_check_variable_set_equals_compiled_checks():
    vs = _with("b = a + 1", "a = p_t6 + p_sb")
    assert check_variable_set(vs) == compile_variable_set(vs).checks


def test_successful_row_has_empty_message():
    assert _check("x = 1")[3].message == ""


def test_successful_row_has_no_span():
    assert _check("x = 1")[3].span is None


def test_cycle_reported_on_first_row():
    assert _check("a = b + 1", "b = a + 1")[3].message == "Circular definition: a → b → a."


def test_cycle_reported_on_second_row():
    assert _check("a = b + 1", "b = a + 1")[4].message == "Circular definition: b → a → b."


def test_cycle_error_points_at_the_name():
    assert _check("a = b + 1", "b = a + 1")[3].span == (0, 1)


def test_cycle_rows_are_not_ok():
    checks = _check("a = b + 1", "b = a + 1")
    assert [checks[3].ok, checks[4].ok] == [False, False]


def test_dependent_of_error_row_message():
    assert _check("a = p_t6 + p_sb", "b = a * 2")[4].message == "Uses 'a', which has an error."


def test_dependent_of_error_row_span_is_first_reference():
    assert _check("a = p_t6 + p_sb", "b = a * 2")[4].span == (4, 5)


def test_dependent_of_error_row_is_not_ok():
    assert _check("a = p_t6 + p_sb", "b = a * 2")[4].ok is False


def test_rename_breaks_users_with_suggestion():
    # Review Focus 3 (#16, ticket #20): renaming a used variable shows "Unknown name" with a suggestion.
    checks = _check("L2 = dist(p_sb, p_t9)", "D = lateral(p_t9, v_inv) / L")
    assert checks[4].message == "Unknown name 'L'. Did you mean 'L2'?"


def test_duplicate_name_message_names_the_earlier_row():
    assert _check("x = 1", "x = 2")[4].message == "'x' is already defined in row 4."


def test_duplicate_name_leaves_the_earlier_row_ok():
    assert _check("x = 1", "x = 2")[3].ok is True


def test_duplicate_name_span_is_the_name():
    assert _check("x = 1", "x = 2")[4].span == (0, 1)


def test_keypoint_name_clash_message():
    assert _check("p_sb = 1")[3].message == "'p_sb' is a keypoint name."


def test_keypoint_name_clash_span_is_the_name():
    assert _check("p_sb = 1")[3].span == (0, 4)


def test_p_t_name_clash_message():
    assert _check("p_t = 1")[3].message == "'p_t' is a keypoint name."


def test_function_name_clash_message():
    assert _check("dist = 1")[3].message == "'dist' is a function name."


def test_function_name_clash_span_is_the_name():
    assert _check("dist = 1")[3].span == (0, 4)


def test_family_member_clash_message():
    assert _check(THETA_ROW, "theta_3 = 1")[4].message == "'theta_3' clashes with family member theta_3."


def test_family_member_clash_span_is_the_name():
    assert _check(THETA_ROW, "theta_3 = 1")[4].span == (0, 7)


def test_pinned_row_must_define_its_name_message():
    vs = VariableSet((Definition("start = p_sb", pinned=True),) + VariableSet.default().definitions[1:])
    assert check_variable_set(vs)[0].message == "This row must define origin."


def test_pinned_row_must_define_its_name_span():
    vs = VariableSet((Definition("start = p_sb", pinned=True),) + VariableSet.default().definitions[1:])
    assert check_variable_set(vs)[0].span == (0, 5)


def test_pinned_row_type_message():
    d = VariableSet.default().definitions
    vs = VariableSet((d[0], Definition("v_ref = p_sb", pinned=True), d[2]))
    assert check_variable_set(vs)[1].message == "v_ref must be a vector."


def test_pinned_row_type_span_is_the_formula():
    d = VariableSet.default().definitions
    vs = VariableSet((d[0], Definition("v_ref = p_sb", pinned=True), d[2]))
    assert check_variable_set(vs)[1].span == (8, 12)


def test_pinned_origin_must_be_a_point_message():
    d = VariableSet.default().definitions
    vs = VariableSet((Definition("origin = v_inv", pinned=True), d[1], d[2]))
    assert check_variable_set(vs)[0].message == "origin must be a point."


def test_big_set_checks_quickly():
    # Review Focus 4 (#16, ticket #20): live checking of a 200-row set keeps typing responsive.
    rows = [f"x{k} = angle(v_inv, p_t{1 + k % 9} - p_sb) * {k}" for k in range(1, 198)]
    vs = _with(*rows)
    assert len(vs.definitions) == 200
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        check_variable_set(vs)
        best = min(best, time.perf_counter() - t0)
    assert best < 0.5


def test_save_load_round_trip(tmp_path):
    vs = _with("x = 1", "bad = p_t6 + p_sb", "L = dist(p_sb, p_t1)")
    path = tmp_path / "set.fintrack-vars"
    save_variable_set(vs, path)
    assert load_variable_set(path) == vs


def test_save_writes_the_documented_json(tmp_path):
    path = tmp_path / "set.fintrack-vars"
    save_variable_set(_with("x = 1"), path)
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "format": "fintrack-vars",
        "schema_version": 1,
        "definitions": [
            {"text": "origin = p_sb", "pinned": True, "label": "Origin"},
            {"text": "v_ref = mid(p_eyeL, p_eyeR) - p_sb", "pinned": True, "label": "Reference vector"},
            {"text": "v_inv = -v_ref", "pinned": True, "label": "Inverse reference vector"},
            {"text": "x = 1", "pinned": False},
        ],
    }


def test_save_leaves_no_temp_file_behind(tmp_path):
    save_variable_set(_with("x = 1"), tmp_path / "set.fintrack-vars")
    assert [p.name for p in tmp_path.iterdir()] == ["set.fintrack-vars"]


def test_non_ascii_text_survives_save_and_load(tmp_path):
    vs = _with("θ6 = 1")
    path = tmp_path / "set.fintrack-vars"
    save_variable_set(vs, path)
    assert load_variable_set(path) == vs


def _load_error(path) -> str:
    with pytest.raises(KinematicsError) as info:
        load_variable_set(path)
    return str(info.value)


def test_load_invalid_json(tmp_path):
    # Review Focus 5 (#16, ticket #20): a corrupt file gives a readable KinematicsError.
    path = tmp_path / "bad.fintrack-vars"
    path.write_text("{not json", encoding="utf-8")
    assert _load_error(path) == "This file isn't a fintrack variable set (not valid JSON)."


def test_load_wrong_format(tmp_path):
    path = tmp_path / "other.fintrack-vars"
    path.write_text(json.dumps({"format": "something-else", "schema_version": 1, "definitions": []}), encoding="utf-8")
    assert _load_error(path) == "This file isn't a fintrack variable set."


def test_load_newer_schema(tmp_path):
    path = tmp_path / "new.fintrack-vars"
    path.write_text(json.dumps({"format": "fintrack-vars", "schema_version": 2, "definitions": []}), encoding="utf-8")
    assert _load_error(path) == "This variable set was saved by a newer fintrack; update fintrack to open it."


def test_load_adds_missing_reference_frame(tmp_path):
    path = tmp_path / "min.fintrack-vars"
    path.write_text(
        json.dumps({"format": "fintrack-vars", "schema_version": 1, "definitions": [{"text": "x = 1", "pinned": False}]}),
        encoding="utf-8",
    )
    assert load_variable_set(path) == _with("x = 1")
