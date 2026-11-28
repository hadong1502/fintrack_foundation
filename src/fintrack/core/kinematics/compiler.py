"""Whole-set compiler and the .fintrack-vars file (ticket #20 of spec #16).

Parses and checks every row of a VariableSet. Rows may refer to each other in any order: they are checked in
dependency order, and cycles, name clashes and errors that spread to dependents are reported per row.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

from fintrack.core.kinematics.checker import FUNCTIONS, KEYPOINT_SYMBOLS, CompiledRow, Symbol, check_row
from fintrack.core.kinematics.language import (
    BinOp,
    Call,
    FormulaError,
    Neg,
    Node,
    ParsedRow,
    RangeRef,
    Ref,
    parse_definition,
)
from fintrack.core.kinematics.types import (
    REFERENCE_FRAME_NAMES,
    Definition,
    KinematicsError,
    RowCheck,
    ValueType,
    VariableSet,
)

FORMAT_NAME = "fintrack-vars"
SCHEMA_VERSION = 1
_PINNED_TYPES = (ValueType.POINT, ValueType.VECTOR, ValueType.VECTOR)
_PINNED_WORDS = ("point", "vector", "vector")
_MEMBER_RE = re.compile(r"^(.+)_(\d+)$")
# Fixed columns of the export CSVs; a variable with one of these names would overwrite it.
EXPORT_COLUMN_NAMES = ("frame", "time_ms", "in_window", "file", "source_pose_file")


@dataclass(frozen=True)
class CompiledSet:
    checks: list[RowCheck]  # one per definition, same order as the set
    rows: dict[str, CompiledRow]  # only rows that checked clean, by name
    order: list[str]  # clean row names in dependency order (dependencies first)


def _head_ref(n: Ref, row: ParsedRow) -> bool:
    """Whether p_t[...] reaches p_t[-1] (the point p_sb - v_inv) for some member of the row."""
    idx = n.index
    if idx is None:
        return False
    if idx.var is None:
        return idx.offset == -1
    if row.family_range is None or idx.var != row.family_var:
        return False
    lo, hi = row.family_range
    return lo <= -1 - idx.offset <= hi


def _refs(node: Node, row: ParsedRow) -> list[tuple[str, tuple[int, int]]]:
    """Names referenced by a tree, in text order, with the span of each reference. p_t[-1] counts as a
    reference to v_inv."""
    out: list[tuple[str, tuple[int, int]]] = []
    stack: list[Node] = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, (Ref, RangeRef)):
            out.append((n.name, n.span))
            if isinstance(n, Ref) and n.name == "p_t" and _head_ref(n, row):
                out.append(("v_inv", n.span))
        elif isinstance(n, Call):
            stack.extend(n.args)
        elif isinstance(n, BinOp):
            stack.extend((n.left, n.right))
        elif isinstance(n, Neg):
            stack.append(n.operand)
    out.sort(key=lambda r: r[1])
    return out


def _fail(name: str | None, message: str, span: tuple[int, int]) -> RowCheck:
    return RowCheck(name, False, message, span, None, "", ())


def _find_cycle(start: str, deps: dict[str, list[str]]) -> list[str] | None:
    """A reference path start -> ... -> start through the given graph (depth-first), or None."""
    visited: set[str] = set()
    stack: list[tuple[str, int]] = [(start, 0)]
    path = [start]
    while stack:
        node, i = stack.pop()
        nxt = deps.get(node, [])
        if i >= len(nxt):
            path.pop()
            continue
        stack.append((node, i + 1))
        child = nxt[i]
        if child == start:
            return path + [start]
        if child in visited or child not in deps:
            continue
        visited.add(child)
        path.append(child)
        stack.append((child, 0))
    return None


def compile_variable_set(variable_set: VariableSet) -> CompiledSet:
    defs = variable_set.definitions
    checks: list[RowCheck | None] = [None] * len(defs)
    parsed: dict[int, ParsedRow] = {}
    for i, d in enumerate(defs):
        try:
            parsed[i] = parse_definition(d.text)
        except FormulaError as e:
            checks[i] = _fail(None, e.message, e.span)

    families = {p.name: p.family_range for p in parsed.values() if p.family_range is not None}
    pinned_index = {i: k for k, i in enumerate(j for j, d in enumerate(defs) if d.pinned)}
    first_row: dict[str, int] = {}
    nodes: dict[str, int] = {}  # rows that take part in the dependency graph
    err_names: set[str] = set()  # row names that exist but cannot be used
    for i, p in parsed.items():
        n = p.name
        msg: str | None = None
        reserved = n in KEYPOINT_SYMBOLS or n == "p_t"  # a reference to the name still means the keypoint
        if n in KEYPOINT_SYMBOLS or n == "p_t":
            msg = f"'{n}' is a keypoint name."
        elif n in FUNCTIONS:
            msg = f"'{n}' is a function name."
        elif n in EXPORT_COLUMN_NAMES:
            msg = f"'{n}' is an export column name."
        elif n in first_row:
            msg = f"'{n}' is already defined in row {first_row[n] + 1}."
        elif p.family_range is None and (m := _MEMBER_RE.match(n)) is not None:
            fam, k = m.group(1), int(m.group(2))
            rng = families.get(fam)
            if rng is not None and rng[0] <= k <= rng[1]:
                msg = f"'{n}' clashes with family member {fam}_{k}."
        pin = pinned_index.get(i, 99)
        if msg is None and pin < 3 and n != REFERENCE_FRAME_NAMES[pin]:
            msg = f"This row must define {REFERENCE_FRAME_NAMES[pin]}."
        if msg is None:
            first_row[n] = i
            nodes[n] = i
            continue
        checks[i] = _fail(n, msg, p.name_span)
        if not reserved and n not in first_row:
            err_names.add(n)
    err_names -= set(nodes)

    refs = {n: _refs(parsed[i].expr, parsed[i]) for n, i in nodes.items()}
    deps = {n: list(dict.fromkeys(r for r, _ in rs if r in nodes)) for n, rs in refs.items()}

    # Kahn's algorithm: whatever is left over is in a cycle or depends on one.
    indeg = {n: len(d) for n, d in deps.items()}
    users: dict[str, list[str]] = {n: [] for n in nodes}
    for n, ds in deps.items():
        for d in ds:
            users[d].append(n)
    ready = [n for n in nodes if indeg[n] == 0]
    topo: list[str] = []
    head = 0
    while head < len(ready):
        n = ready[head]
        head += 1
        topo.append(n)
        for u in users[n]:
            indeg[u] -= 1
            if indeg[u] == 0:
                ready.append(u)
    stuck = set(nodes) - set(topo)
    cyc_graph = {n: [d for d in deps[n] if d in stuck] for n in stuck}
    for n in stuck:
        cycle = _find_cycle(n, cyc_graph)
        if cycle is not None:
            checks[nodes[n]] = _fail(n, "Circular definition: " + " → ".join(cycle) + ".", parsed[nodes[n]].name_span)
    for n in stuck:
        if checks[nodes[n]] is None:
            bad = next((r, s) for r, s in refs[n] if r in stuck)
            checks[nodes[n]] = _fail(n, f"Uses '{bad[0]}', which has an error.", bad[1])
    err_names |= stuck

    # Every usable row name is a candidate for "did you mean"; unusable names are never reached because their users
    # stop earlier with "Uses ..., which has an error.". Keypoint names get no placeholder: they mean the keypoint.
    symbols: dict[str, Symbol] = {
        p.name: Symbol(ValueType.NUMBER, "")
        for p in parsed.values()
        if p.name not in KEYPOINT_SYMBOLS and p.name != "p_t"
    }
    rows: dict[str, CompiledRow] = {}
    order: list[str] = []
    for n in topo:
        i = nodes[n]
        p = parsed[i]
        bad_ref = next(((r, s) for r, s in refs[n] if r in err_names), None)
        if bad_ref is not None:
            checks[i] = _fail(n, f"Uses '{bad_ref[0]}', which has an error.", bad_ref[1])
            err_names.add(n)
            continue
        try:
            row = check_row(p, symbols)
        except FormulaError as e:
            checks[i] = _fail(n, e.message, e.span)
            err_names.add(n)
            continue
        pin = pinned_index.get(i, 99)
        if pin < 3 and (row.value_type is not _PINNED_TYPES[pin] or row.members):
            checks[i] = _fail(n, f"{n} must be a {_PINNED_WORDS[pin]}.", p.expr.span)
            err_names.add(n)
            continue
        symbols[n] = Symbol(row.value_type, row.unit, row.members)
        rows[n] = row
        order.append(n)
        checks[i] = RowCheck(n, True, "", None, row.value_type, row.unit, row.members)
    return CompiledSet([c for c in checks if c is not None], rows, order)


def check_variable_set(variable_set: VariableSet) -> list[RowCheck]:
    return compile_variable_set(variable_set).checks


def give_plain_permissions(fd: int) -> None:
    """Give a file made by tempfile.mkstemp (mode 0600) the mode a plain open() would create: 0666 minus the umask,
    so exports and variable-set files can be shared with labmates. Windows has no such bits; nothing to do there."""
    if not hasattr(os, "fchmod"):
        return
    mask = os.umask(0)
    os.umask(mask)
    os.fchmod(fd, 0o666 & ~mask)


def variable_set_bytes(variable_set: VariableSet) -> bytes:
    """The .fintrack-vars file content of ``variable_set`` (UTF-8 JSON)."""
    payload = {
        "format": FORMAT_NAME,
        "schema_version": SCHEMA_VERSION,
        "definitions": [d.to_dict() for d in variable_set.definitions],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")


def save_variable_set(variable_set: VariableSet, path: str | os.PathLike) -> None:
    """Write the set as UTF-8 JSON, to a temporary name first and then moved into place."""
    target = Path(path)
    data = variable_set_bytes(variable_set)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=target.name + ".", suffix=".tmp")
    try:
        give_plain_permissions(fd)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def load_variable_set(path: str | os.PathLike) -> VariableSet:
    """Read a .fintrack-vars file. Raises KinematicsError with a readable message."""
    try:
        raw = Path(path).read_bytes()
    except OSError as e:
        raise KinematicsError(f"Couldn't read {Path(path).name}: {e.strerror or e}.") from e
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError as e:  # JSONDecodeError and UnicodeDecodeError
        raise KinematicsError("This file isn't a fintrack variable set (not valid JSON).") from e
    not_ours = KinematicsError("This file isn't a fintrack variable set.")
    if not isinstance(data, dict) or data.get("format") != FORMAT_NAME:
        raise not_ours
    version = data.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise not_ours
    if version > SCHEMA_VERSION:
        raise KinematicsError("This variable set was saved by a newer fintrack; update fintrack to open it.")
    items = data.get("definitions")
    if not isinstance(items, list) or not all(isinstance(x, dict) and isinstance(x.get("text"), str) for x in items):
        raise not_ours
    defs = [Definition.from_dict(x) for x in items]
    pinned = [d for d in defs if d.pinned]
    rest = [d for d in defs if not d.pinned]
    missing = list(VariableSet.default().definitions[len(pinned) :])
    return VariableSet(tuple(pinned + missing + rest))
