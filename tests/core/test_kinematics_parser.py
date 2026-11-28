"""Acceptance tests for ticket #20 (formula language), task 1: tokenizer and parser, part of #16 (user story k).
Spans are [start, end) character offsets into the definition text."""

from __future__ import annotations

import pytest

from fintrack.core.kinematics.language import (
    BinOp,
    Call,
    FormulaError,
    Neg,
    Num,
    ParsedRow,
    RangeRef,
    Ref,
    parse_definition,
)


def _error(text: str) -> FormulaError:
    with pytest.raises(FormulaError) as info:
        parse_definition(text)
    return info.value


def _idx(index) -> tuple:
    return (index.var, index.offset)


FAMILY = "theta[i] = angle(v_inv, p_t[i] - p_sb) for i = 1..9"
RANGE_MSG = "The range must go from a smaller to a larger whole number between 0 and 99."
FAMILY_MSG = "A family row needs both name[i] and 'for i = a..b'."


# --- successful parses -------------------------------------------------------------------------------------


def test_parses_simple_assignment():
    assert parse_definition("origin = p_sb") == ParsedRow(
        text="origin = p_sb",
        name="origin",
        name_span=(0, 6),
        family_var=None,
        family_range=None,
        expr=Ref("p_sb", None, (9, 13)),
    )


def test_family_row_has_variable_and_range():
    row = parse_definition(FAMILY)
    assert (row.name, row.name_span, row.family_var, row.family_range) == ("theta", (0, 5), "i", (1, 9))


def test_family_row_expression_is_a_call_over_the_whole_call_text():
    row = parse_definition(FAMILY)
    assert (type(row.expr), row.expr.func, row.expr.span, len(row.expr.args)) == (Call, "angle", (11, 38), 2)


def test_family_row_first_call_argument_is_a_plain_reference():
    assert parse_definition(FAMILY).expr.args[0] == Ref("v_inv", None, (17, 22))


def test_family_row_second_call_argument_is_a_subtraction_spanning_both_operands():
    arg = parse_definition(FAMILY).expr.args[1]
    assert (type(arg), arg.op, arg.span) == (BinOp, "-", (24, 37))


def test_family_row_subtraction_left_operand_is_an_indexed_reference():
    left = parse_definition(FAMILY).expr.args[1].left
    assert (left.name, _idx(left.index), left.span) == ("p_t", ("i", 0), (24, 30))


def test_family_row_subtraction_right_operand_is_a_plain_reference():
    assert parse_definition(FAMILY).expr.args[1].right == Ref("p_sb", None, (33, 37))


def test_precedence_and_left_associativity():
    expected = BinOp(
        "-",
        BinOp("-", Num(1.0, (4, 5)), Num(2.0, (8, 9)), (4, 9)),
        BinOp("*", Num(3.0, (12, 13)), Num(4.0, (16, 17)), (12, 17)),
        (4, 17),
    )
    assert parse_definition("x = 1 - 2 - 3 * 4").expr == expected


def test_division_is_left_associative_with_multiplication():
    expected = BinOp(
        "*",
        BinOp("/", Num(8.0, (4, 5)), Num(2.0, (8, 9)), (4, 9)),
        Num(4.0, (12, 13)),
        (4, 13),
    )
    assert parse_definition("x = 8 / 2 * 4").expr == expected


def test_parentheses_override_precedence():
    expr = parse_definition("x = (1 - 2) * 3").expr
    assert (expr.op, expr.left.op) == ("*", "-")


def test_unary_minus():
    assert parse_definition("v_inv = -v_ref").expr == Neg(Ref("v_ref", None, (9, 14)), (8, 14))


def test_double_unary_minus_nests():
    assert type(parse_definition("x = - -a").expr.operand) is Neg


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("x[i] = theta[i-1] for i = 1..9", ("i", -1)),
        ("x[i] = theta[i+1] for i = 1..9", ("i", 1)),
        ("x[i] = theta[i] for i = 1..9", ("i", 0)),
        ("x = theta[3]", (None, 3)),
    ],
)
def test_index_offsets(text, expected):
    assert _idx(parse_definition(text).expr.index) == expected


def test_indexed_reference_spans_name_through_closing_bracket():
    assert parse_definition("x = theta[3]").expr.span == (4, 12)


def test_zero_index_of_keypoint_family():
    assert _idx(parse_definition("x = p_t[0]").expr.index) == (None, 0)


def test_range_argument_names_the_series():
    arg = parse_definition("Phi[i] = sum(phi[1..i]) for i = 1..9").expr.args[0]
    assert (type(arg), arg.name) == (RangeRef, "phi")


def test_range_argument_bounds():
    arg = parse_definition("Phi[i] = sum(phi[1..i]) for i = 1..9").expr.args[0]
    assert (_idx(arg.lo), _idx(arg.hi)) == ((None, 1), ("i", 0))


def test_range_argument_span_covers_name_and_brackets():
    assert parse_definition("Phi[i] = sum(phi[1..i]) for i = 1..9").expr.args[0].span == (13, 22)


def test_decimal_literal():
    assert parse_definition("x = 0.5 * p_t1").expr.left == Num(0.5, (4, 7))


def test_call_with_no_arguments_has_empty_args():
    assert parse_definition("x = f()").expr.args == ()


def test_whitespace_may_be_tabs():
    assert parse_definition("x\t=\t1").expr == Num(1.0, (4, 5))


# --- errors, one per row of the message table --------------------------------------------------------------


def test_error_whitespace_only_message():
    assert _error("   ").message == "Write a definition like name = formula."


def test_error_whitespace_only_span():
    assert _error("   ").span == (0, 3)


def test_error_empty_text_message():
    assert _error("").message == "Write a definition like name = formula."


def test_error_point_text_without_equals_message():
    assert _error("theta angle(a, b)").message == "A definition needs '=': name = formula."


def test_error_point_text_without_equals_span():
    assert _error("theta angle(a, b)").span == (0, 17)


def test_error_bad_target_message():
    assert _error("1x=5").message == (
        "'1x' can't be a variable name: use letters, digits and _, starting with a letter."
    )


def test_error_bad_target_span():
    assert _error("1x=5").span == (0, 2)


def test_error_ascii_character_not_allowed_message():
    assert _error("x = 2 ^ 3").message == "'^' isn't allowed in a formula."


def test_error_ascii_character_not_allowed_span():
    assert _error("x = 2 ^ 3").span == (6, 7)


def test_error_non_ascii_letter_message():
    assert _error("θ6 = p_t6").message == (
        "'θ' isn't allowed in a formula; use plain letters, for example theta."
    )


def test_error_non_ascii_letter_span():
    assert _error("θ6 = p_t6").span == (0, 1)


def test_error_non_breaking_space_span():
    assert _error("x = p_t6").span == (1, 2)


def test_error_unexpected_token_message():
    assert _error("x = * 2").message == "Unexpected '*'."


def test_error_unexpected_token_span():
    assert _error("x = * 2").span == (4, 5)


def test_error_two_values_in_a_row_flags_the_second_message():
    assert _error("x = 1 2").message == "Unexpected '2'."


def test_error_two_values_in_a_row_flags_the_second_span():
    assert _error("x = 1 2").span == (6, 7)


def test_error_missing_value_at_end_message():
    assert _error("x = 1 +").message == "Expected a value here."


def test_error_missing_value_at_end_span_is_last_character():
    # One character at the end of the text, clamped to the text: (len - 1, len).
    assert _error("x = 1 +").span == (6, 7)


def test_error_missing_closing_bracket_message():
    assert _error("x = theta[i").message == "Expected ']' here."


def test_error_missing_closing_bracket_span():
    assert _error("x = theta[i").span == (10, 11)


def test_error_missing_number_after_index_sign_message():
    assert _error("x = theta[i+").message == "Expected a number here."


def test_error_missing_number_after_index_sign_span():
    assert _error("x = theta[i+").span == (11, 12)


def test_error_unclosed_parenthesis_message():
    assert _error("x = (1 + 2").message == "This '(' is never closed."


def test_error_unclosed_parenthesis_points_at_the_opening_one():
    assert _error("x = (1 + 2").span == (4, 5)


def test_error_malformed_for_clause_message():
    assert _error("x[i] = 1 for i = 1").message == "Write the range as: for i = 1..9."


def test_error_malformed_for_clause_spans_from_for_to_end():
    assert _error("x[i] = 1 for i = 1").span == (9, 18)


def test_error_for_bounds_reversed_message():
    assert _error("x[i] = 1 for i = 9..1").message == RANGE_MSG


def test_error_for_bounds_reversed_span_is_the_bounds():
    assert _error("x[i] = 1 for i = 9..1").span == (17, 21)


def test_error_for_upper_bound_above_99_message():
    assert _error("x[i] = 1 for i = 1..100").message == RANGE_MSG


def test_error_family_target_without_for_message():
    assert _error("theta[i] = 1").message == FAMILY_MSG


def test_error_family_target_without_for_span_is_target():
    assert _error("theta[i] = 1").span == (0, 8)


def test_error_for_without_family_target_message():
    assert _error("theta = 1 for i = 1..9").message == FAMILY_MSG


def test_error_for_without_family_target_span_is_target():
    assert _error("theta = 1 for i = 1..9").span == (0, 5)


def test_error_too_long_message():
    text = "x = 1" + " + 1" * 249  # 1001 characters
    assert (len(text), _error(text).message) == (1001, "A definition can be at most 1000 characters.")


def test_error_too_long_span_runs_from_1000_to_end():
    assert _error("x = 1" + " + 1" * 249).span == (1000, 1001)


def test_error_too_deep_message():
    text = "x = " + "(" * 51 + "1" + ")" * 51
    assert _error(text).message == "This formula is nested too deeply."


def test_error_too_deep_points_at_opening_token_of_depth_51():
    text = "x = " + "(" * 51 + "1" + ")" * 51
    assert _error(text).span == (54, 55)


def test_error_number_literal_over_20_characters_message():
    literal = "9" * 21
    assert _error("x = " + literal).message == f"'{literal}' is not a number fintrack can use."


def test_error_number_literal_over_20_characters_span_is_the_literal():
    assert _error("x = " + "9" * 21).span == (4, 25)


# --- hostile input -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "x = __import__('os').system('echo hi')",
        "x = p_t6.__class__",
        "x = (lambda: 1)()",
        "x = [a for a in b]",
        "x = " + "(" * 200 + "1" + ")" * 200,
        "x = 1e309",
        "x = " + "9" * 400,
        "x = 'abc'",
        "x = p_t6; y = 1",
        "x = \x00",
        "",
        "a" * 5000,
    ],
)
def test_hostile_inputs_raise_formula_error_only(text):
    with pytest.raises(FormulaError):
        parse_definition(text)
