"""Type and unit checker for one definition row (spec #16, ticket #20 task 2).

Walks a parsed row, gives every node a (type, unit) and collects the variables it uses. A family row is walked once
per member value of its family variable, so index bounds are checked per value. Nothing is evaluated.
"""

from __future__ import annotations

import difflib
from collections.abc import Mapping
from dataclasses import dataclass

from fintrack.core.kinematics.language import (
    BinOp,
    Call,
    FormulaError,
    Index,
    Neg,
    Node,
    Num,
    ParsedRow,
    RangeRef,
    Ref,
)
from fintrack.core.kinematics.types import KEYPOINT_NAMES, ValueType

POINT, VECTOR, NUMBER, ANGLE, SUMMARY = (
    ValueType.POINT,
    ValueType.VECTOR,
    ValueType.NUMBER,
    ValueType.ANGLE,
    ValueType.SUMMARY,
)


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


@dataclass(frozen=True)
class _Fn:
    min_args: int
    max_args: int | None  # None = no upper limit
    wanted: str


def _fixed(n: int, wanted: str) -> _Fn:
    return _Fn(n, n, wanted)


# Only the keys (the function names) are public.
FUNCTIONS: Mapping[str, _Fn] = {
    "angle": _fixed(2, "two vectors"),
    "mid": _Fn(2, None, "points"),
    "dist": _fixed(2, "two points, or a point and a vector"),
    "lateral": _fixed(2, "a point and a vector"),
    "along": _fixed(2, "a point and a vector"),
    "at": _fixed(2, "a vector and a point"),
    "len": _fixed(1, "a vector"),
    "dot": _fixed(2, "two vectors"),
    "cross": _fixed(2, "two vectors"),
    "perp": _fixed(1, "a vector"),
    "unit": _fixed(1, "a vector"),
    "abs": _fixed(1, "a number"),
    "rad": _fixed(1, "an angle or an angular velocity"),
    "smooth": _Fn(1, 2, "a number"),
    "vel": _fixed(1, "a number"),
    "unwrap": _fixed(1, "an angle"),
    "sum": _Fn(1, None, "a range like phi[1..9] or several numbers"),
    "mean": _Fn(1, None, "a range like phi[1..9] or several numbers"),
    "tmax": _fixed(1, "a number"),
    "tmin": _fixed(1, "a number"),
    "tmean": _fixed(1, "a number"),
    "tabsmax": _fixed(1, "a number"),
    "tvalue": _fixed(2, "a number"),
}

KEYPOINT_SYMBOLS: Mapping[str, Symbol] = {name: Symbol(POINT, "px") for name in KEYPOINT_NAMES}

_T = tuple[ValueType, str]
_NUM = frozenset({NUMBER, ANGLE})
_NUMERIC = frozenset({NUMBER, ANGLE, SUMMARY})
_WORDS = {POINT: "point", VECTOR: "vector", NUMBER: "number", ANGLE: "angle", SUMMARY: "summary"}
_VERBS = {"+": "add", "-": "subtract", "*": "multiply", "/": "divide"}

# Functions with fixed argument types: name -> (allowed types per argument, result).
_V = frozenset({VECTOR})
_P = frozenset({POINT})
_SIMPLE: dict[str, tuple[tuple[frozenset[ValueType], ...], _T]] = {
    "angle": ((_V, _V), (ANGLE, "deg")),
    "dist": ((_P, frozenset({POINT, VECTOR})), (NUMBER, "px")),
    "lateral": ((_P, _V), (NUMBER, "px")),
    "along": ((_P, _V), (NUMBER, "px")),
    "at": ((_V, _P), (VECTOR, "px")),
    "len": ((_V,), (NUMBER, "px")),
    "dot": ((_V, _V), (NUMBER, "px²")),
    "cross": ((_V, _V), (NUMBER, "px²")),
    "perp": ((_V,), (VECTOR, "px")),
    "unit": ((_V,), (VECTOR, "px")),
    "unwrap": ((frozenset({ANGLE}),), (ANGLE, "deg")),
}


def _article(vt: ValueType) -> str:
    word = _WORDS[vt]
    return ("an " if word[0] in "aeiou" else "a ") + word


def _desc(t: _T) -> str:
    vt, unit = t
    if vt in (POINT, VECTOR):
        return _article(vt)
    return f"{_article(vt)} ({unit})"


def _num_type(unit: str) -> _T:
    return (ANGLE, "deg") if unit == "deg" else (NUMBER, unit)


def _is_literal(node: Node) -> bool:
    return isinstance(node, Num) or (isinstance(node, Neg) and _is_literal(node.operand))


def _mul_div_unit(op: str, lu: str, ru: str) -> str:
    if lu == "" or ru == "":
        return ""
    if op == "*":
        if ru == "1":
            return lu
        if lu == "1":
            return ru
        return ""
    if ru == "1":
        return lu
    if lu == ru:
        return "1"
    return ""


class _Walker:
    def __init__(self, row: ParsedRow, symbols: Mapping[str, Symbol], var_value: int | None):
        self.row = row
        self.symbols = symbols
        self.var_value = var_value
        self.node_types: dict[Node, _T] = {}
        self.deps: set[str] = set()

    # -- helpers --------------------------------------------------------------------------------------------

    def text(self, node: Node) -> str:
        s, e = node.span
        return self.row.text[s:e]

    def unknown(self, kind: str, name: str, span: tuple[int, int]) -> FormulaError:
        candidates = list(self.symbols) + list(KEYPOINT_SYMBOLS) + list(FUNCTIONS)
        lowered = {c.lower(): c for c in candidates}
        close = difflib.get_close_matches(name.lower(), list(lowered), n=1, cutoff=0.6)
        suffix = f" Did you mean '{lowered[close[0]]}'?" if close else ""
        return FormulaError(f"Unknown {kind} '{name}'.{suffix}", span)

    def index_value(self, idx: Index) -> int:
        if idx.var is None:
            return idx.offset
        if idx.var != self.row.family_var or self.var_value is None:
            raise FormulaError(f"'{idx.var}' only works in a row with 'for {idx.var} = a..b'.", idx.span)
        return self.var_value + idx.offset

    def when(self, idx: Index) -> str:
        return f" (when {idx.var} = {self.var_value})" if idx.var is not None else ""

    def family_symbol(self, name: str, span: tuple[int, int]) -> Symbol:
        """The symbol behind an indexed or ranged reference; raises for unknown and non-family names."""
        sym = KEYPOINT_SYMBOLS.get(name) or self.symbols.get(name)
        if sym is None:
            raise self.unknown("name", name, span)
        if not sym.members:
            raise FormulaError(f"{name} is not a family, so it can't take [ ].", span)
        return sym

    def member_error(self, name: str, sym: Symbol, k: int, idx: Index, span: tuple[int, int]) -> FormulaError:
        return FormulaError(
            f"{name}[{k}] doesn't exist: {name} is defined for {sym.members[0]}..{sym.members[-1]}."
            + self.when(idx),
            span,
        )

    def expect(self, node: Node, t: _T, allowed: frozenset[ValueType], func: str) -> None:
        if t[0] not in allowed:
            raise FormulaError(
                f"{func} needs {FUNCTIONS[func].wanted}; {self.text(node)} is {_article(t[0])}", node.span
            )

    # -- walk -----------------------------------------------------------------------------------------------

    def check(self, node: Node) -> _T:
        if isinstance(node, Num):
            t: _T = (NUMBER, "1")
        elif isinstance(node, Ref):
            t = self.ref(node)
        elif isinstance(node, RangeRef):
            raise FormulaError(
                f"A range like {self.text(node)} can only go inside sum(...) or mean(...).", node.span
            )
        elif isinstance(node, Neg):
            t = self.neg(node)
        elif isinstance(node, BinOp):
            t = self.binop(node)
        else:
            t = self.call(node)
        self.node_types[node] = t
        return t

    def ref(self, node: Ref) -> _T:
        name, idx = node.name, node.index
        if idx is None:
            if name in KEYPOINT_SYMBOLS:
                return (POINT, "px")
            sym = self.symbols.get(name)
            if sym is None:
                raise self.unknown("name", name, node.span)
            if sym.members:
                first, last = sym.members[0], sym.members[-1]
                raise FormulaError(
                    f"{name} is a family; pick a member like {name}[{first}] or a range like {name}[{first}..{last}].",
                    node.span,
                )
            self.deps.add(name)
            return (sym.value_type, sym.unit)
        if name == "p_t":
            k = self.index_value(idx)
            if not -1 <= k <= 9:
                raise FormulaError(
                    f"p_t[{k}] doesn't exist: the body chain goes from p_t[-1] (p_sb - v_inv, the head end) "
                    "to p_t[9]." + self.when(idx),
                    node.span,
                )
            if k == -1:
                v_inv = self.symbols.get("v_inv")
                if v_inv is None or v_inv.value_type is not VECTOR or v_inv.members:
                    raise FormulaError("p_t[-1] needs v_inv to be a vector.", node.span)
                self.deps.add("v_inv")
            return (POINT, "px")
        sym = self.family_symbol(name, node.span)
        k = self.index_value(idx)
        if k not in sym.members:
            raise self.member_error(name, sym, k, idx, node.span)
        self.deps.add(name)
        return (sym.value_type, sym.unit)

    def range_type(self, node: RangeRef) -> _T:
        sym = self.family_symbol(node.name, node.span)
        lo, hi = self.index_value(node.lo), self.index_value(node.hi)
        for k, idx in ((lo, node.lo), (hi, node.hi)):
            if k not in sym.members:
                raise self.member_error(node.name, sym, k, idx, idx.span)
        if lo > hi:
            raise FormulaError(f"The range {self.text(node)} must go from a smaller to a larger number.", node.span)
        t = (sym.value_type, sym.unit)
        if t[0] not in _NUM:
            raise FormulaError(
                f"{self.text(node)} is a range of {_WORDS[t[0]]}s; sum and mean need numbers or angles.", node.span
            )
        self.deps.add(node.name)
        self.node_types[node] = t
        return t

    def neg(self, node: Neg) -> _T:
        t = self.check(node.operand)
        if t[0] == POINT:
            raise FormulaError("can't negate a point", node.span)
        return t

    def binop(self, node: BinOp) -> _T:
        op, verb = node.op, _VERBS[node.op]
        lt, rt = self.check(node.left), self.check(node.right)
        L, R = lt[0], rt[0]
        generic = FormulaError(f"can't {verb} {_article(L)} and {_article(R)}", node.span)
        if L in _NUMERIC and R in _NUMERIC:
            if op in "+-":
                lu, ru = lt[1], rt[1]
                if lu == ru:
                    unit = lu
                elif _is_literal(node.left):
                    unit = ru
                elif _is_literal(node.right):
                    unit = lu
                elif lu == "":
                    unit = ru
                elif ru == "":
                    unit = lu
                else:
                    raise FormulaError(f"can't {verb} {_desc(lt)} and {_desc(rt)}", node.span)
            else:
                unit = _mul_div_unit(op, lt[1], rt[1])
            return (SUMMARY, unit) if L == R == SUMMARY else _num_type(unit)
        if op in "+-":
            if L == POINT and R == POINT:
                if op == "+":
                    a, b = self.text(node.left), self.text(node.right)
                    raise FormulaError(f"can't add two points; did you mean mid({a}, {b}) or {a} - {b}?", node.span)
                return (VECTOR, "px")
            if L == POINT and R == VECTOR:
                return (POINT, "px")
            if L == VECTOR and R == VECTOR:
                return (VECTOR, "px")
            raise generic
        if op == "*":
            if L == R == VECTOR:
                raise FormulaError("can't multiply two vectors; use dot(u, v) or cross(u, v)", node.span)
            if (L == VECTOR and R in _NUM) or (L in _NUM and R == VECTOR):
                return (VECTOR, "px")
            raise generic
        if L == VECTOR and R in _NUM:
            return (VECTOR, "px")
        raise generic

    def call(self, node: Call) -> _T:
        f, args = node.func, node.args
        spec = FUNCTIONS.get(f)
        if spec is None:
            start = node.span[0]
            raise self.unknown("function", f, (start, start + len(f)))
        n = len(args)
        if n < spec.min_args or (spec.max_args is not None and n > spec.max_args):
            if spec.min_args == spec.max_args:
                need = str(spec.min_args)
            elif spec.max_args is None:
                need = f"at least {spec.min_args}"
            else:
                need = f"{spec.min_args} or {spec.max_args}"
            raise FormulaError(f"{f} needs {need} argument(s); got {n}.", node.span)

        if f in _SIMPLE:
            allowed, result = _SIMPLE[f]
            for arg, kinds in zip(args, allowed):
                self.expect(arg, self.check(arg), kinds, f)
            return result
        if f == "mid":
            for arg in args:
                self.expect(arg, self.check(arg), _P, f)
            return (POINT, "px")
        if f in ("sum", "mean"):
            return self.sum_mean(node)
        if f == "abs":
            t = self.check(args[0])
            self.expect(args[0], t, _NUMERIC, f)
            return t
        if f == "rad":
            t = self.check(args[0])
            self.expect(args[0], t, _NUMERIC, f)
            if t[1] not in ("deg", "deg/s"):
                raise FormulaError(f"rad needs {spec.wanted}; {self.text(args[0])} is {_desc(t)}", args[0].span)
            unit = "rad" if t[1] == "deg" else "rad/s"
            return (SUMMARY, unit) if t[0] == SUMMARY else (NUMBER, unit)
        if f == "smooth":
            t = self.check(args[0])
            self.expect(args[0], t, frozenset({POINT, VECTOR, NUMBER, ANGLE}), f)
            if n == 2:
                self.whole_number(args[1], 1, 1001, f)
            return t
        if f == "vel":
            t = self.check(args[0])
            self.expect(args[0], t, _NUM, f)
            return (NUMBER, t[1] + "/s" if t[1] else "")
        # tmax, tmin, tmean, tabsmax, tvalue
        t = self.check(args[0])
        self.expect(args[0], t, _NUM, f)
        if f == "tvalue":
            self.whole_number(args[1], 0, 10**9, f)
        return (SUMMARY, t[1])

    def whole_number(self, node: Node, lo: int, hi: int, func: str) -> None:
        self.check(node)
        if not (isinstance(node, Num) and node.value == int(node.value) and lo <= node.value <= hi):
            raise FormulaError(f"{func} needs a whole number here.", node.span)

    def sum_mean(self, node: Call) -> _T:
        f, args = node.func, node.args
        wanted = FUNCTIONS[f].wanted
        if len(args) == 1 and isinstance(args[0], RangeRef):
            return _num_type(self.range_type(args[0])[1])
        types = [self.check(a) for a in args]
        for a, t in zip(args, types):
            self.expect(a, t, _NUM, f)
        if len(args) == 1:
            raise FormulaError(f"{f} needs {wanted}; {self.text(args[0])} is a single {_WORDS[types[0][0]]}", node.span)
        for a, t in zip(args[1:], types[1:]):
            if t[1] != types[0][1]:
                raise FormulaError(
                    f"{f} needs numbers of the same unit; {self.text(a)} is {_desc(t)} but the first is {_desc(types[0])}.",
                    a.span,
                )
        return _num_type(types[0][1])


def check_row(row: ParsedRow, symbols: Mapping[str, Symbol]) -> CompiledRow:
    """Check one row against the symbols visible to it. Raises FormulaError with a span into row.text."""
    if row.family_var is None or row.family_range is None:
        values: list[int | None] = [None]
        members: tuple[int, ...] = ()
    else:
        members = tuple(range(row.family_range[0], row.family_range[1] + 1))
        values = list(members)
    first: _T | None = None
    first_nodes: dict[Node, _T] = {}
    deps: set[str] = set()
    for v in values:
        walker = _Walker(row, symbols, v)
        result = walker.check(row.expr)
        deps |= walker.deps
        if first is None:
            first, first_nodes = result, walker.node_types
        elif result != first or walker.node_types != first_nodes:
            raise FormulaError(
                f"Internal error: members of {row.name} differ in type (at {row.family_var} = {v}).", row.expr.span
            )
    assert first is not None
    return CompiledRow(row, first[0], first[1], members, frozenset(deps), first_nodes)
