"""Formula language for kinematics definitions: tokenizer and parser (ticket #20, part of #16).

Only fintrack's own tokenizer and recursive-descent parser read user text; nothing is ever evaluated as Python.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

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


MAX_LENGTH = 1000
MAX_DEPTH = 50
MAX_NUMBER_CHARS = 20
MAX_FAMILY_BOUND = 99

_NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_NUMBER_RE = re.compile(r"[0-9]+(?:\.[0-9]+)?")
_TARGET_RE = re.compile(r"([A-Za-z][A-Za-z0-9_]*)(?:[ \t]*\[[ \t]*([A-Za-z][A-Za-z0-9_]*)[ \t]*\])?")
_SINGLE = "+-*/()[],="
_BLANK = " \t"


@dataclass(frozen=True)
class _Tok:
    kind: str  # "NAME", "NUM", "END", or the operator/punctuation text itself (including "..")
    text: str
    start: int
    end: int

    @property
    def span(self) -> tuple[int, int]:
        return (self.start, self.end)


def _tokenize(text: str) -> list[_Tok]:
    tokens: list[_Tok] = []
    pos, n = 0, len(text)
    while pos < n:
        ch = text[pos]
        if ch in _BLANK:
            pos += 1
        elif ch.isascii() and ch.isalpha():
            m = _NAME_RE.match(text, pos)
            tokens.append(_Tok("NAME", m.group(), pos, m.end()))
            pos = m.end()
        elif ch.isascii() and ch.isdigit():
            m = _NUMBER_RE.match(text, pos)
            if len(m.group()) > MAX_NUMBER_CHARS:
                raise FormulaError(f"'{m.group()}' is not a number fintrack can use.", (pos, m.end()))
            tokens.append(_Tok("NUM", m.group(), pos, m.end()))
            pos = m.end()
        elif text.startswith("..", pos):
            tokens.append(_Tok("..", "..", pos, pos + 2))
            pos += 2
        elif ch in _SINGLE:
            tokens.append(_Tok(ch, ch, pos, pos + 1))
            pos += 1
        elif ch.isascii():
            raise FormulaError(f"'{ch}' isn't allowed in a formula.", (pos, pos + 1))
        else:
            raise FormulaError(
                f"'{ch}' isn't allowed in a formula; use plain letters, for example theta.", (pos, pos + 1)
            )
    tokens.append(_Tok("END", "", n, n))
    return tokens


class _Parser:
    def __init__(self, text: str, tokens: list[_Tok], pos: int):
        self.text = text
        self.tokens = tokens
        self.pos = pos
        self.depth = 0

    @property
    def tok(self) -> _Tok:
        return self.tokens[self.pos]

    def peek(self) -> _Tok:
        return self.tokens[min(self.pos + 1, len(self.tokens) - 1)]

    def advance(self) -> _Tok:
        t = self.tokens[self.pos]
        if t.kind != "END":
            self.pos += 1
        return t

    def unexpected(self) -> FormulaError:
        tok = self.tok
        if tok.kind == "END":
            return self.expected("a value")
        return FormulaError(f"Unexpected '{tok.text}'.", tok.span)

    def expected(self, what: str) -> FormulaError:
        n = len(self.text)
        return FormulaError(f"Expected {what} here.", (max(n - 1, 0), max(n, 1)))

    def enter(self, tok: _Tok) -> None:
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise FormulaError("This formula is nested too deeply.", tok.span)

    def leave(self) -> None:
        self.depth -= 1

    # Every parse method returns (node, height). Height counts operator, unary-minus, call and parenthesis
    # levels below a node (a leaf is 0). With the enclosing nesting in self.depth, the total never exceeds
    # MAX_DEPTH, so later recursive walks over the tree are safe.
    def link(self, op_tok: _Tok, left: tuple[Node, int], right: tuple[Node, int]) -> tuple[Node, int]:
        height = 1 + max(left[1], right[1])
        if self.depth + height > MAX_DEPTH:
            raise FormulaError("This formula is nested too deeply.", op_tok.span)
        node = BinOp(op_tok.kind, left[0], right[0], (left[0].span[0], right[0].span[1]))
        return node, height

    def expr(self) -> tuple[Node, int]:
        acc = self.term()
        while self.tok.kind in ("+", "-"):
            op_tok = self.advance()
            acc = self.link(op_tok, acc, self.term())
        return acc

    def term(self) -> tuple[Node, int]:
        acc = self.unary()
        while self.tok.kind in ("*", "/"):
            op_tok = self.advance()
            acc = self.link(op_tok, acc, self.unary())
        return acc

    def unary(self) -> tuple[Node, int]:
        if self.tok.kind == "-":
            minus = self.advance()
            self.enter(minus)
            operand, height = self.unary()
            self.leave()
            return Neg(operand, (minus.start, operand.span[1])), height + 1
        return self.primary()

    def primary(self) -> tuple[Node, int]:
        tok = self.tok
        if tok.kind == "NUM":
            self.advance()
            return Num(float(tok.text), tok.span), 0
        if tok.kind == "(":
            self.advance()
            self.enter(tok)
            inner, height = self.expr()
            close = self.close_paren(tok)
            self.leave()
            return replace(inner, span=(tok.start, close.end)), height + 1
        if tok.kind == "NAME":
            self.advance()
            if self.tok.kind == "(":
                return self.call(tok)
            if self.tok.kind == "[":
                open_b = self.advance()
                self.enter(open_b)
                index = self.index()
                close = self.expect_close("]")
                self.leave()
                return Ref(tok.text, index, (tok.start, close.end)), 0
            return Ref(tok.text, None, tok.span), 0
        raise self.unexpected()

    def close_paren(self, open_tok: _Tok) -> _Tok:
        if self.tok.kind == ")":
            return self.advance()
        if self.tok.kind == "END":
            raise FormulaError("This '(' is never closed.", open_tok.span)
        raise self.unexpected()

    def expect_close(self, kind: str) -> _Tok:
        if self.tok.kind == kind:
            return self.advance()
        if self.tok.kind == "END":
            raise self.expected(f"'{kind}'")
        raise self.unexpected()

    def call(self, name: _Tok) -> tuple[Node, int]:
        open_tok = self.advance()
        self.enter(open_tok)
        args: list[Node] = []
        height = 0
        if self.tok.kind != ")":
            while True:
                node, h = self.arg()
                args.append(node)
                height = max(height, h)
                if self.tok.kind != ",":
                    break
                self.advance()
        close = self.close_paren(open_tok)
        self.leave()
        return Call(name.text, tuple(args), (name.start, close.end)), height + 1

    def arg(self) -> tuple[Node, int]:
        # A range such as phi[1..i] is only allowed as a whole call argument.
        if self.tok.kind == "NAME" and self.peek().kind == "[":
            save = self.pos
            name = self.advance()
            open_b = self.advance()
            self.enter(open_b)
            lo = self.index()
            if self.tok.kind == "..":
                self.advance()
                hi = self.index()
                close = self.expect_close("]")
                self.leave()
                if self.tok.kind not in (",", ")", "END"):
                    raise self.unexpected()
                return RangeRef(name.text, lo, hi, (name.start, close.end)), 0
            self.leave()
            self.pos = save
        return self.expr()

    def int_token(self) -> _Tok:
        tok = self.tok
        if tok.kind == "NUM" and tok.text.isdigit():
            return self.advance()
        if tok.kind == "END":
            raise self.expected("a number")
        raise self.unexpected()

    def index(self) -> Index:
        tok = self.tok
        if tok.kind == "-":  # a literal negative index, as in p_t[-1]
            self.advance()
            num = self.int_token()
            return Index(None, -int(num.text), (tok.start, num.end))
        if tok.kind == "NUM" and tok.text.isdigit():
            self.advance()
            return Index(None, int(tok.text), tok.span)
        if tok.kind == "NAME":
            self.advance()
            if self.tok.kind in ("+", "-"):
                sign = self.advance().kind
                num = self.int_token()
                offset = int(num.text) * (1 if sign == "+" else -1)
                return Index(tok.text, offset, (tok.start, num.end))
            return Index(tok.text, 0, tok.span)
        raise self.unexpected()


def _parse_for_clause(parser: _Parser) -> tuple[str, tuple[int, int]]:
    for_tok = parser.advance()
    rest = parser.tokens[parser.pos :]
    well_formed = (
        [t.kind for t in rest] == ["NAME", "=", "NUM", "..", "NUM", "END"]
        and rest[2].text.isdigit()
        and rest[4].text.isdigit()
    )
    if not well_formed:
        raise FormulaError("Write the range as: for i = 1..9.", (for_tok.start, len(parser.text)))
    var, lo_tok, hi_tok = rest[0], rest[2], rest[4]
    lo, hi = int(lo_tok.text), int(hi_tok.text)
    if not (0 <= lo <= hi <= MAX_FAMILY_BOUND):
        raise FormulaError(
            "The range must go from a smaller to a larger whole number between 0 and 99.",
            (lo_tok.start, hi_tok.end),
        )
    return var.text, (lo, hi)


def parse_definition(text: str) -> ParsedRow:
    """Parse "name = formula" or "name[i] = formula for i = a..b". Raises FormulaError, nothing else."""
    if not text.strip(_BLANK):
        raise FormulaError("Write a definition like name = formula.", (0, max(1, len(text))))
    if len(text) > MAX_LENGTH:
        raise FormulaError("A definition can be at most 1000 characters.", (MAX_LENGTH, len(text)))
    tokens = _tokenize(text)
    eq_idx = next((i for i, t in enumerate(tokens) if t.kind == "="), None)
    if eq_idx is None:
        raise FormulaError("A definition needs '=': name = formula.", (0, len(text)))
    eq = tokens[eq_idx]
    target = text[: eq.start]
    stripped = target.strip(_BLANK)
    if not stripped:
        raise FormulaError("Unexpected '='.", eq.span)
    t_start = len(target) - len(target.lstrip(_BLANK))
    t_span = (t_start, t_start + len(stripped))
    m = _TARGET_RE.fullmatch(stripped)
    if m is None:
        raise FormulaError(
            f"'{stripped}' can't be a variable name: use letters, digits and _, starting with a letter.", t_span
        )
    name, bracket_var = m.group(1), m.group(2)

    parser = _Parser(text, tokens, eq_idx + 1)
    expr, _ = parser.expr()
    family_var: str | None = None
    family_range: tuple[int, int] | None = None
    if parser.tok.kind == "NAME" and parser.tok.text == "for":
        family_var, family_range = _parse_for_clause(parser)
    elif parser.tok.kind != "END":
        raise parser.unexpected()
    if bracket_var != family_var:
        raise FormulaError("A family row needs both name[i] and 'for i = a..b'.", t_span)
    return ParsedRow(text, name, (t_start, t_start + len(name)), family_var, family_range, expr)
