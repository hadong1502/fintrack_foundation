"""Type and unit checker for one definition row (spec #16, ticket #20 task 2). Stub: not implemented yet."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from fintrack.core.kinematics.language import Node, ParsedRow
from fintrack.core.kinematics.types import KEYPOINT_NAMES, ValueType


@dataclass(frozen=True)
class Symbol:
    value_type: ValueType
    unit: str
    members: tuple[int, ...] = ()  # () = single variable; (1..9) = family


@dataclass(frozen=True)
class CompiledRow:
    parsed: ParsedRow
    value_type: ValueType
    unit: str
    members: tuple[int, ...]
    deps: frozenset[str]  # variable names referenced (keypoints and functions excluded)
    node_types: Mapping[Node, tuple[ValueType, str]]  # type and unit of every node


# Only the keys (the function names) are public.
FUNCTIONS: Mapping[str, object] = {
    name: None
    for name in (
        "angle", "mid", "dist", "lateral", "along", "at", "len", "dot", "cross", "perp", "unit",
        "abs", "rad", "smooth", "vel", "unwrap", "sum", "mean",
        "tmax", "tmin", "tmean", "tabsmax", "tvalue",
    )
}

KEYPOINT_SYMBOLS: Mapping[str, Symbol] = {name: Symbol(ValueType.POINT, "px") for name in KEYPOINT_NAMES}


def check_row(row: ParsedRow, symbols: Mapping[str, Symbol]) -> CompiledRow:
    raise NotImplementedError
