"""Inner-loop tests for the formula parser (rulings beyond the acceptance tests)."""

from __future__ import annotations

import pytest

from fintrack.core.kinematics.language import FormulaError, parse_definition

DEEP = "This formula is nested too deeply."


def _error(text: str) -> FormulaError:
    with pytest.raises(FormulaError) as info:
        parse_definition(text)
    return info.value


def test_unary_minus_chain_over_limit_is_too_deep_not_recursion_error():
    err = _error("x = " + "-" * 51 + "1")
    assert (err.message, err.span) == (DEEP, (54, 55))


def test_unary_minus_chain_at_limit_parses():
    assert parse_definition("x = " + "-" * 50 + "1").expr is not None


def test_nested_brackets_and_calls_count_towards_depth():
    err = _error("x = " + "f(" * 51 + "1" + ")" * 51)
    assert (err.message, err.span) == (DEEP, (4 + 2 * 50 + 1, 4 + 2 * 50 + 2))


def test_long_unary_chain_at_1000_characters_raises_formula_error_only():
    assert _error("x = " + "-" * 996).message == DEEP


def test_bracket_variable_different_from_for_variable():
    err = _error("x[j] = 1 for i = 1..2")
    assert (err.message, err.span) == ("A family row needs both name[i] and 'for i = a..b'.", (0, 4))


def test_parenthesised_node_span_includes_parentheses():
    assert parse_definition("x = (1 + 2)").expr.span == (4, 11)


def test_range_followed_by_operator_is_rejected():
    assert _error("x = sum(phi[1..i] + 1)").message == "Unexpected '+'."


def test_range_outside_call_argument_is_rejected():
    assert _error("x = phi[1..3]").message == "Unexpected '..'."


def test_unclosed_call_parenthesis():
    err = _error("x = f(1, 2")
    assert (err.message, err.span) == ("This '(' is never closed.", (5, 6))


def test_long_operator_chain_is_too_deep_at_the_51st_level():
    err = _error("x = " + "+".join(["1"] * 60))
    # operator k sits at offset 3 + 2k; the 51st level is operator 51
    assert (err.message, err.span) == (DEEP, (105, 106))


def test_997_character_operator_chain_raises_formula_error_not_recursion_error():
    assert _error("x=1" + "+1" * 497).message == DEEP


def test_chain_of_40_terms_parses_and_is_safe_to_compare_and_print():
    row = parse_definition("x = " + "+".join(["1"] * 40))
    assert row == parse_definition(row.text)
    assert repr(row)


def test_mixed_multiplicative_chain_counts_towards_depth():
    err = _error("x = " + "*".join(["2"] * 60))
    assert (err.message, err.span) == (DEEP, (105, 106))


def test_bracket_at_depth_51_is_too_deep():
    err = _error("x = " + "(" * 50 + "a[1]" + ")" * 50)
    assert (err.message, err.span) == (DEEP, (4 + 50 + 1, 4 + 50 + 2))


def test_bracket_at_depth_50_parses():
    assert parse_definition("x = " + "(" * 49 + "a[1]" + ")" * 49).expr.name == "a"
