"""Formula language for kinematics definitions: tokenizer and parser (ticket #20, part of #16)."""

from __future__ import annotations

from dataclasses import dataclass

from fintrack.core.kinematics.types import KinematicsError


class FormulaError(KinematicsError):
    """A definition cannot be read; carries a plain-words message and a [start, end) span into the text."""

    def __init__(self, message: str, span: tuple[int, int]):
        super().__init__(message)
        self.message = message
        self.span = span


@dataclass(frozen=True)
class Index:
    var: str | None
    offset: int
    span: tuple[int, int]


@dataclass(frozen=True)
class Num:
    value: float
    span: tuple[int, int]


@dataclass(frozen=True)
class Ref:
    name: str
    index: Index | None
    span: tuple[int, int]


@dataclass(frozen=True)
class RangeRef:
    name: str
    lo: Index
    hi: Index
    span: tuple[int, int]


@dataclass(frozen=True)
class Call:
    func: str
    args: tuple[Node, ...]
    span: tuple[int, int]


@dataclass(frozen=True)
class BinOp:
    op: str
    left: Node
    right: Node
    span: tuple[int, int]


@dataclass(frozen=True)
class Neg:
    operand: Node
    span: tuple[int, int]


Node = Num | Ref | RangeRef | Call | BinOp | Neg


@dataclass(frozen=True)
class ParsedRow:
    text: str
    name: str
    name_span: tuple[int, int]
    family_var: str | None
    family_range: tuple[int, int] | None
    expr: Node


def parse_definition(text: str) -> ParsedRow:
    raise NotImplementedError
