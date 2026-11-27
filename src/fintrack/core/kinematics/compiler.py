"""Whole-set compiler for the kinematics formula language (ticket #20 of spec #16)."""

from __future__ import annotations

from dataclasses import dataclass

from fintrack.core.kinematics.checker import CompiledRow
from fintrack.core.kinematics.types import RowCheck, VariableSet


@dataclass(frozen=True)
class CompiledSet:
    checks: list[RowCheck]  # one per definition, same order as the set
    rows: dict[str, CompiledRow]  # only rows that checked clean, by name
    order: list[str]  # clean row names in dependency order (dependencies first)


def compile_variable_set(variable_set: VariableSet) -> CompiledSet:
    raise NotImplementedError("compile_variable_set is implemented by ticket #20 of spec #16")
