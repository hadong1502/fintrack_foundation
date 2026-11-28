"""Per-frame evaluation of a VariableSet on a pose track (spec #16, ticket #21).

Walks the #20 syntax trees (never Python eval). Values per node: point = (T, 2) array, vector = ``Vec`` (direction
and start, both (T, 2)), number or angle = (T,) float64, summary or literal = Python float. Image y points down, so
angles, ``cross`` and ``lateral`` flip y: counter-clockwise on screen is positive. A missing keypoint gives NaN in
every dependent value; degenerate inputs (zero-length vectors, division by zero) give NaN too.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd

from fintrack.core.kinematics.compiler import compile_variable_set
from fintrack.core.kinematics.language import BinOp, Call, Index, Neg, Node, Num, ParsedRow, RangeRef, Ref
from fintrack.core.kinematics.types import (
    KEYPOINT_NAMES,
    Evaluation,
    GeometryItem,
    KinematicsError,
    ValueType,
    VariableSet,
)

if TYPE_CHECKING:
    from fintrack.core.types import PoseTrack

_KEYPOINT_INDEX = {name: i for i, name in enumerate(KEYPOINT_NAMES)}
_TRACE_TYPES = (ValueType.NUMBER, ValueType.ANGLE)


class Vec(NamedTuple):
    """A vector: image-coordinate direction and the point it starts at, both (T, 2)."""

    dir: np.ndarray
    start: np.ndarray


def _is_point(v) -> bool:
    return isinstance(v, np.ndarray) and v.ndim == 2


def _col(k):
    """A number as a column that broadcasts against (T, 2) coordinates."""
    return k[:, None] if isinstance(k, np.ndarray) else k


def _scalar_or_array(out: np.ndarray):
    return float(out) if out.ndim == 0 else out


def _div(a, b):
    """a / b with NaN (missing) where b is zero."""
    b = np.asarray(b, dtype=float)
    zero = b == 0
    return _scalar_or_array(np.where(zero, np.nan, np.asarray(a, dtype=float) / np.where(zero, 1.0, b)))


def _flip(a: np.ndarray) -> np.ndarray:
    """Image (x, y) -> screen (x, -y)."""
    return a * np.array([1.0, -1.0])


def _length(a: np.ndarray) -> np.ndarray:
    return np.hypot(a[:, 0], a[:, 1])


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[:, 0] * (-v[:, 1]) - (-u[:, 1]) * v[:, 0]


def _dot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[:, 0] * v[:, 0] + u[:, 1] * v[:, 1]


def _safe(n: np.ndarray) -> np.ndarray:
    """A length that is safe to divide by (zero replaced by one; callers mask those frames to NaN)."""
    return np.where(n == 0, 1.0, n)


def _angle(u: Vec, v: Vec) -> np.ndarray:
    ang = np.degrees(np.arctan2(_cross(u.dir, v.dir), _dot(u.dir, v.dir)))
    ang = np.where(ang <= -180.0, ang + 360.0, ang)
    return np.where((_length(u.dir) == 0) | (_length(v.dir) == 0), np.nan, ang)


def _lateral(p: np.ndarray, v: Vec) -> np.ndarray:
    n = _length(v.dir)
    return np.where(n == 0, np.nan, _cross(v.dir, p - v.start) / _safe(n))


def _along(p: np.ndarray, v: Vec) -> np.ndarray:
    n = _length(v.dir)
    return np.where(n == 0, np.nan, _dot(_flip(v.dir), _flip(p - v.start)) / _safe(n))


def _dist(p: np.ndarray, q) -> np.ndarray:
    if isinstance(q, Vec):
        return np.abs(_lateral(p, q))
    return _length(p - q)


def _unit(v: Vec) -> Vec:
    n = _length(v.dir)
    return Vec(np.where((n == 0)[:, None], np.nan, v.dir / _safe(n)[:, None]), v.start)


def _perp(v: Vec) -> Vec:
    return Vec(np.stack([v.dir[:, 1], -v.dir[:, 0]], axis=1), v.start)


def _mid(*pts: np.ndarray) -> np.ndarray:
    return np.mean(np.stack(pts), axis=0)


def _reduce(f: Callable[..., np.ndarray], values: Sequence):
    """sum or mean over the members, per frame; a missing member makes the frame missing. The result is a float
    only when every member is a float; otherwise floats are broadcast against the per-frame arrays."""
    arrs = np.broadcast_arrays(*[np.asarray(v, dtype=float) for v in values])
    return _scalar_or_array(f(np.stack(arrs), axis=0))


# Plain functions: name -> callable on evaluated arguments. Task 2 adds the time functions and summaries here.
_FUNCTIONS: dict[str, Callable] = {
    "angle": _angle,
    "mid": _mid,
    "dist": _dist,
    "lateral": _lateral,
    "along": _along,
    "at": lambda v, a: Vec(v.dir, a),
    "len": lambda v: _length(v.dir),
    "dot": lambda u, v: _dot(u.dir, v.dir),
    "cross": lambda u, v: _cross(u.dir, v.dir),
    "perp": _perp,
    "unit": _unit,
    "abs": np.abs,
    "rad": np.radians,
}
_TIME_FUNCTIONS = frozenset({"smooth", "vel", "unwrap", "tmax", "tmin", "tmean", "tabsmax", "tvalue"})


def _unwrap(a: np.ndarray, period: float = 360.0) -> np.ndarray:
    """Unwrap an angle trace (degrees, or radians with period 2*pi) over the finite values in order; missing frames
    stay missing."""
    out = np.array(a, dtype=float)
    ok = np.isfinite(out)
    if ok.sum() > 1:
        out[ok] = np.unwrap(out[ok], period=period)
    return out


def _wrap(a: np.ndarray, period: float = 360.0) -> np.ndarray:
    """Wrap an angle into (-period/2, period/2]: (-180, 180] degrees, or (-pi, pi] radians."""
    half = period / 2.0
    w = np.mod(a, period)
    return np.where(w > half, w - period, w)


def _gradient(x: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """d x / d frame over the frames that have a value; a missing frame stays missing and its neighbours use the
    nearest frames with data (np.gradient with the real frame spacing)."""
    out = np.full(x.shape, np.nan)
    ok = np.isfinite(x)
    if ok.sum() >= 2:
        out[ok] = np.gradient(x[ok], frames[ok])
    return out


def _rolling_mean(a: np.ndarray, n: int) -> np.ndarray:
    """Centred rolling mean over n frames that skips missing neighbours. A frame whose own value is missing stays
    missing (never filled from its neighbours); edge frames use their partial window."""
    if a.shape[0] == 0:
        return a.copy()
    out = pd.DataFrame(a.reshape(a.shape[0], -1)).rolling(n, center=True, min_periods=1).mean().to_numpy()
    out = out.reshape(a.shape)
    out[np.isnan(a)] = np.nan
    return out


class _Evaluator:
    def __init__(self, track: PoseTrack, store: dict, fps: float, window: tuple[int, int] | None):
        self.xy = np.asarray(track.xy, dtype=float)
        self.T = self.xy.shape[0]
        self.store = store  # column name -> value, for everything evaluated so far
        self.var: int | None = None  # value of the family variable while walking a family member
        self.frames = np.asarray(track.frames)
        self.fps = fps
        self.in_window = np.ones(self.T, dtype=bool) if window is None else (
            (self.frames >= window[0]) & (self.frames <= window[1])
        )
        self.node_types: dict = {}  # checked (type, unit) of every node of the row being walked
        self.vals: dict | None = None  # id(node) -> value for the column being walked; None = not recording
        self.unwrapped: set[str] = set()  # columns whose row is an unwrap(...) result

    def keypoint(self, name: str) -> np.ndarray:
        return self.xy[:, _KEYPOINT_INDEX[name]]

    def chain_point(self, k: int) -> np.ndarray:
        """p_t[k]: the body chain point; p_t[-1] is the head end, p_sb - v_inv."""
        if k == -1:
            return self.keypoint("p_sb") - self.store["v_inv"].dir
        return self.keypoint("p_sb" if k == 0 else f"p_t{k}")

    def index(self, idx: Index) -> int:
        return idx.offset if idx.var is None else self.var + idx.offset

    def ref(self, node: Ref):
        if node.index is None:
            if node.name in _KEYPOINT_INDEX:
                return self.keypoint(node.name)
            return self.store[node.name]
        k = self.index(node.index)
        if node.name == "p_t":
            return self.chain_point(k)
        return self.store[f"{node.name}_{k}"]

    def walk(self, node: Node):
        v = self._walk(node)
        if self.vals is not None:
            self.vals[id(node)] = v
        return v

    def _walk(self, node: Node):
        if isinstance(node, Num):
            return float(node.value)
        if isinstance(node, Ref):
            return self.ref(node)
        if isinstance(node, Neg):
            v = self.walk(node.operand)
            return Vec(-v.dir, v.start) if isinstance(v, Vec) else -v
        if isinstance(node, BinOp):
            return self.binop(node.op, self.walk(node.left), self.walk(node.right))
        return self.call(node)

    def binop(self, op: str, a, b):
        if isinstance(a, Vec) or isinstance(b, Vec) or _is_point(a) or _is_point(b):
            return self.geometric(op, a, b)
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        return _div(a, b)

    def geometric(self, op: str, a, b):
        if _is_point(a):
            if isinstance(b, Vec):  # p + v is a point
                return a + b.dir if op == "+" else a - b.dir
            return Vec(a - b, b)  # p - q starts at q
        if isinstance(a, Vec) and isinstance(b, Vec):  # u +- v starts at u's start
            return Vec(a.dir + b.dir if op == "+" else a.dir - b.dir, a.start)
        if isinstance(a, Vec):  # v * k, v / k keep v's start
            return Vec(a.dir * _col(b) if op == "*" else _div(a.dir, _col(b)), a.start)
        return Vec(b.dir * _col(a), b.start)  # k * v

    def call(self, node: Call):
        f = node.func
        if f in ("sum", "mean"):
            if len(node.args) == 1 and isinstance(node.args[0], RangeRef):
                rng = node.args[0]
                values = [self.store[f"{rng.name}_{k}"] for k in range(self.index(rng.lo), self.index(rng.hi) + 1)]
            else:
                values = [self.walk(a) for a in node.args]
            return _reduce(np.sum if f == "sum" else np.mean, values)
        if f in _TIME_FUNCTIONS:
            return self.time_function(node)
        return _FUNCTIONS[f](*[self.walk(a) for a in node.args])

    def is_angle(self, node: Node) -> bool:
        return self.node_types[node][0] is ValueType.ANGLE

    def angle_period(self, node: Node) -> float | None:
        """360 for an angle in degrees, 2*pi for one in radians (rad(...) of an angle), None for anything else."""
        vt, unit = self.node_types[node]
        if vt is ValueType.ANGLE:
            return 360.0
        if vt is ValueType.NUMBER and unit == "rad":
            return 2.0 * math.pi
        return None

    def is_unwrapped(self, node: Node) -> bool:
        """Whether the value is an unwrap(...) result (directly, through rad/smooth/negation, or a row defined so)."""
        if isinstance(node, Call):
            if node.func == "unwrap":
                return True
            return node.func in ("rad", "smooth") and self.is_unwrapped(node.args[0])
        if isinstance(node, Neg):
            return self.is_unwrapped(node.operand)
        if isinstance(node, Ref) and node.name not in _KEYPOINT_INDEX and node.name != "p_t":
            col = node.name if node.index is None else f"{node.name}_{self.index(node.index)}"
            return col in self.unwrapped
        return False

    def series(self, v) -> np.ndarray:
        return np.broadcast_to(np.asarray(v, dtype=float), (self.T,))

    def time_function(self, node: Call):
        f, args = node.func, node.args
        x = self.walk(args[0])
        if f == "smooth":
            n = int(args[1].value) if len(args) == 2 else 5
            if isinstance(x, Vec):
                return Vec(_rolling_mean(x.dir, n), _rolling_mean(x.start, n))
            if _is_point(x):
                return _rolling_mean(x, n)
            x = self.series(x)
            period = self.angle_period(args[0])
            if period is None:
                return _rolling_mean(x, n)
            if self.is_unwrapped(args[0]):  # smooth(unwrap(a)) stays unwrapped
                return _rolling_mean(_unwrap(x, period), n)
            return _wrap(_rolling_mean(_unwrap(x, period), n), period)
        if f == "unwrap":
            return _unwrap(self.series(x))
        if f == "vel":
            x = self.series(x)
            period = self.angle_period(args[0])
            if period is not None:
                x = _unwrap(x, period)
            if self.T < 2:
                return np.full(self.T, np.nan)
            return _gradient(x, self.frames.astype(float)) * self.fps
        return self.summary(f, self.series(x), args)

    def summary(self, f: str, x: np.ndarray, args) -> float:
        if f == "tvalue":
            hit = self.in_window & (self.frames == int(args[1].value))
            return float(x[hit][0]) if hit.any() else math.nan
        vals = x[self.in_window]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return math.nan
        if f == "tmax":
            return float(vals.max())
        if f == "tmin":
            return float(vals.min())
        if f == "tmean":
            return float(vals.mean())
        return float(vals[np.argmax(np.abs(vals))])  # tabsmax: signed, first on a tie


class _Geometry:
    """Builds the GeometryItems of one column from the values recorded while it was walked. Arrays are indexed to
    the requested frames (a copy) when an item is made, so nothing shares memory with the track."""

    def __init__(self, ev: _Evaluator, frame_numbers: Sequence[int] | None, store: dict[str, tuple]):
        self.ev = ev
        self.store = store  # column name -> its items, for every column done so far
        self.rows: np.ndarray | None = None
        if frame_numbers is not None:
            at = {int(f): i for i, f in enumerate(ev.frames)}
            self.rows = np.array([at.get(int(f), -1) for f in frame_numbers], dtype=int)

    def take(self, a: np.ndarray) -> np.ndarray:
        if self.rows is None:
            return np.array(a, dtype=float)
        out = np.full((len(self.rows),) + a.shape[1:], np.nan)
        ok = self.rows >= 0
        out[ok] = a[self.rows[ok]]
        return out

    def item(self, kind: str, label: str, *pts: np.ndarray) -> GeometryItem:
        return GeometryItem(kind, np.stack([self.take(p) for p in pts], axis=1), label)

    def column(self, row: ParsedRow, col: str, vals: dict) -> tuple:
        self.row, self.vals, self.col = row, vals, col
        return tuple(self.node(row.expr, True))

    @staticmethod
    def merge(*groups) -> list:
        """The items of the groups in order, each object once."""
        out: list = []
        for g in groups:
            for it in g:
                if not any(it is o for o in out):
                    out.append(it)
        return out

    def text(self, node: Node) -> str:
        return self.row.text[node.span[0] : node.span[1]].strip()

    def node(self, node: Node, top: bool = False) -> list:
        if isinstance(node, Num):
            return []
        if isinstance(node, Ref):
            return self.reference(node, top)
        if isinstance(node, RangeRef):
            ev = self.ev
            return self.merge(*[self.store[f"{node.name}_{k}"] for k in range(ev.index(node.lo), ev.index(node.hi) + 1)])
        label = self.col if top else self.text(node)
        value = self.vals[id(node)]
        if isinstance(node, Neg):
            return self.merge(self.node(node.operand), self.own(value, label))
        if isinstance(node, BinOp):
            return self.merge(self.node(node.left), self.node(node.right), self.own(value, label))
        args = [self.node(a) for a in node.args]
        return self.merge(*args, self.call_items(node, value, label))

    def reference(self, node: Ref, top: bool) -> list:
        ev = self.ev
        if node.index is None:
            if node.name not in _KEYPOINT_INDEX:  # another definition: its items, nothing new
                return list(self.store[node.name])
            name = node.name
        else:
            k = ev.index(node.index)
            if node.name != "p_t":  # a family member
                return list(self.store[f"{node.name}_{k}"])
            name = "p_t[-1]" if k == -1 else "p_sb" if k == 0 else f"p_t{k}"
        return [self.item("point", self.col if top else name, self.vals[id(node)])]

    def own(self, value, label: str) -> list:
        if isinstance(value, Vec):
            return [self.item("vector", label, value.start, value.start + value.dir)]
        if _is_point(value):
            return [self.item("point", label, value)]
        return []

    def call_items(self, node: Call, value, label: str) -> list:
        f = node.func
        if f == "angle":
            u, v = (self.vals[id(a)] for a in node.args)
            return [self.item("angle", label, u.start, u.start + u.dir, u.start + v.dir)]
        if f in ("dist", "lateral", "along"):
            p, q = (self.vals[id(a)] for a in node.args)
            if not isinstance(q, Vec):  # dist(p, q): a vector from p to q
                return [self.item("vector", label, p, q)]
            n2 = _dot(q.dir, q.dir)
            t = _dot(p - q.start, q.dir) / _safe(n2)
            foot = np.where((n2 == 0)[:, None], np.nan, q.start + q.dir * t[:, None])
            axis = self.item("axis", self.text(node.args[1]), q.start, q.start + q.dir)
            return [axis, self.item("projection", label, p, foot)]
        return self.own(value, label)


def evaluate(
    variable_set: VariableSet,
    track: PoseTrack,
    fps: float,
    window: tuple[int, int] | None = None,
    *,
    geometry_frames: Sequence[int] | None = None,
) -> Evaluation:
    """Evaluate every clean row of the set on the track. Rows that fail to check are skipped (they keep their
    RowCheck in ``checks``). ``window`` and ``geometry_frames`` are used by the time summaries and the geometry."""
    try:
        fps_ok = math.isfinite(float(fps)) and float(fps) > 0
    except (TypeError, ValueError):
        fps_ok = False
    if not fps_ok:
        raise KinematicsError("fps must be a positive number.")
    if window is not None and window[0] > window[1]:
        raise KinematicsError("The frame window must start before it ends.")

    compiled = compile_variable_set(variable_set)
    store: dict = {}
    ev = _Evaluator(track, store, float(fps), window)
    geo_store: dict[str, tuple] = {}
    geo = None if geometry_frames is not None and len(geometry_frames) == 0 else _Geometry(ev, geometry_frames, geo_store)
    with np.errstate(all="ignore"):
        for name in compiled.order:
            row = compiled.rows[name]
            ev.node_types = row.node_types
            for m in row.members or (None,):
                ev.var = m
                col = name if m is None else f"{name}_{m}"
                ev.vals = {} if geo is not None else None
                store[col] = ev.walk(row.parsed.expr)
                if ev.is_unwrapped(row.parsed.expr):
                    ev.unwrapped.add(col)
                if geo is not None:
                    geo_store[col] = geo.column(row.parsed, col, ev.vals)
        ev.vals = None

    traces: dict[str, np.ndarray] = {}
    summaries: dict[str, float] = {}
    value_types: dict[str, ValueType] = {}
    units: dict[str, str] = {}
    geometry: dict[str, tuple] = {}
    for check in compiled.checks:  # variable-set row order
        if not check.ok:
            continue
        row = compiled.rows[check.name]
        for m in row.members or (None,):
            col = check.name if m is None else f"{check.name}_{m}"
            value_types[col] = row.value_type
            units[col] = row.unit
            if geo is not None:
                geometry[col] = geo_store[col]
            if row.value_type in _TRACE_TYPES:
                traces[col] = np.broadcast_to(np.asarray(store[col], dtype=np.float64), (ev.T,)).copy()
            elif row.value_type is ValueType.SUMMARY:
                summaries[col] = float(store[col])
    missing = int(np.isnan(ev.xy).any(axis=(1, 2)).sum()) if ev.xy.ndim == 3 else 0
    return Evaluation(
        compiled.checks, traces, summaries, value_types, units, geometry, np.asarray(track.frames), missing
    )


def example_pose() -> PoseTrack:
    """A one-frame bent fish for the empty-state sketch: eyes level above the swim bladder, nine equal tail segments
    each turning a further 8 degrees counter-clockwise on screen."""
    from fintrack.core.types import PoseTrack

    pts = [np.array([190.0, 100.0]), np.array([210.0, 100.0]), np.array([200.0, 120.0])]
    for k in range(1, 10):
        a = math.radians(8.0 * k)
        pts.append(pts[-1] + 14.0 * np.array([math.sin(a), math.cos(a)]))
    return PoseTrack(frames=np.array([0]), xy=np.array(pts)[None], likelihood=np.ones((1, 12)))
