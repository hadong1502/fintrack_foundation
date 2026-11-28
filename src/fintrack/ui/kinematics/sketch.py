"""The fish sketch with live highlighting (spec #16, ticket #22; UX round package P2).

A stylised light-grey fish (outline, skeleton, the 12 keypoints) in the built-in bent example pose or in the real pose
of one ticked file at the trace cursor, turned into the body frame (swim bladder at the widget centre, v_ref pointing
up). On top, in near-black, the reference frame (origin, the v_ref arrow and the v_inv axis), which is always drawn;
then the selected variable's highlight geometry from ``evaluate(..., geometry_frames=...)`` in red: the piece that IS
the value in strong dark red, the pieces it is built from thin and light red. Group variables (``mean``/``sum`` over a
family range) show the tail range, each member's pieces and one dark-red bracket standing for the group value.

Keypoint names are not written on the fish: a side key lists the symbols, and pointing at anything drawn shows its name
and meaning and highlights the matching key entry (and the other way round). Only the selected variable's pieces get
labels, placed greedily so they don't overlap. "+", "−", "Fit", the mouse wheel (around the pointer), dragging and a
double-click zoom and pan the view; at "Fit" (the default) the swim bladder is at the widget centre.

Everything drawn is also exposed as data (``drawn_items``, ``pose_xy``, ``value_text``, ``label_rects``,
``hover_at``) for tests.

Work is lazy: setters only mark the view stale and schedule a repaint; the evaluation runs once when the view is next
painted or queried, so a burst of cursor moves costs one evaluation per repaint. Evaluation is kept cheap on the GUI
thread: only the rows the shown column and the reference axis need are evaluated, with geometry for a block of
``GEOMETRY_BLOCK`` frames around the cursor, and the result is cached, so a cursor move inside the block evaluates
nothing. Screen geometry, hover targets and label places are computed once per view and zoom.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from fintrack.core import KEYPOINTS, SKELETON
from fintrack.core.kinematics import (
    KEYPOINT_NAMES,
    CompiledSet,
    PoseFileEntry,
    VariableSet,
    compile_variable_set,
    evaluate,
    example_pose,
    read_pose_file,
)
from fintrack.core.kinematics.language import Call, RangeRef
from fintrack.ui.kinematics.sketch_key import KEY_ENTRIES, group_label, key_for, meaning, member_text

EXAMPLE_LABEL = "Example pose"
DEFAULT_MEMBER = 6  # spec story 58: families default to tail6
_EXAMPLE_FPS = 100.0  # any positive rate: the example pose is one frame, so no value depends on it
_SB = KEYPOINT_NAMES.index("p_sb")
_EYE_L = KEYPOINT_NAMES.index("p_eyeL")
_EYE_R = KEYPOINT_NAMES.index("p_eyeR")
_TAIL = [KEYPOINT_NAMES.index(f"p_t{k}") for k in range(1, 10)]
_KP_INDEX = {name: i for i, name in enumerate(KEYPOINTS)}

GEOMETRY_BLOCK = 256  # track rows per cached geometry block
_CACHE_SIZE = 8  # cached evaluations (sub-set, file, fps, window, block)
_MARGIN = 36.0  # px kept free around the fish at "Fit"

# Colours (UX round): a light-grey fish, a near-black reference frame, the selected variable in red.
ROLE_COLORS = {"reference": "#1e1e1e", "component": "#ef8f8f", "value": "#8b0000"}
BODY_COLOR = "#c4c4c4"  # outline, skeleton and keypoint dots
_BODY_FILL = QColor("#f7f7f7")
_BODY_DOT = QColor("#d6d6d6")
_HALO = QColor(255, 176, 0, 150)
_WIDTH = {"reference": 1.3, "component": 1.3, "value": 2.8}
_PRIORITY = {"value": 0, "component": 1, "keypoint": 2, "reference": 3}

ZOOM_STEP = 1.25
_ZOOM_MIN, _ZOOM_MAX = 0.2, 25.0
_HOVER_TOLERANCE = 6.0  # px
_KIND_WORDS = {
    "vector": "a vector", "point": "a point", "angle": "an angle", "projection": "a projection onto an axis",
    "axis": "an axis", "range": "the tail range", "group": "the group value",
}  # fmt: skip
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_DIRECTIONS = ((1, -1), (1, 1), (-1, -1), (-1, 1), (1, 0), (-1, 0), (0, -1), (0, 1))  # label candidate offsets


@dataclass(frozen=True)
class DrawnItem:
    kind: str  # "point" | "vector" | "angle" | "projection" | "axis" | "range" | "group"
    xy: np.ndarray  # (k, 2) original pose-pixel coordinates at the shown frame
    label: str
    sign: int = 0  # angle items: +1 / -1 / 0; 0 for every other kind
    dashed: bool = False  # True for projection items
    right_angle_mark: bool = False  # True for projection items
    role: str = "component"  # "reference" | "component" | "value": how it is coloured


@dataclass
class _View:
    """Everything one repaint needs, computed from the widget state in ``_compute``."""

    pose: np.ndarray  # (12, 2) original pixels
    frame: int | None
    items: list[DrawnItem]
    value_text: str
    origin: np.ndarray  # (2,) original pixel drawn at the widget centre
    rotation: np.ndarray  # (2, 2) proper rotation taking the body axis to screen-up
    extent: float  # largest keypoint distance from the origin, original pixels
    column: str | None = None
    display: list[str] = field(default_factory=list)  # per item: the name shown (family index filled in)
    group: bool = False
    group_side: np.ndarray | None = None  # original pixels: the group bracket is drawn on the side away from it
    message: str = ""


@dataclass
class _Shape:
    """Something drawn, in screen pixels: what pointing at it hits and what a label must not cover."""

    name: str
    tip: str
    key: str | None
    priority: int
    segments: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    arcs: list[tuple[np.ndarray, float, float, float]] = field(default_factory=list)  # centre, r, start, sweep (deg)
    dots: list[tuple[np.ndarray, float]] = field(default_factory=list)
    hoverable: bool = True
    ghost: bool = False  # drawn only while highlighted (p_t[0], p_t[-1], origin marker)


@dataclass
class _Label:
    text: str
    rect: QRectF
    anchor: np.ndarray
    color: QColor
    boxed: bool  # the value box: bold on a white background
    leader: bool


@dataclass
class _Scene:
    shapes: list[_Shape]
    labels: list[_Label]
    key_rows: list[tuple[str, str, QRectF]]
    key_box: QRectF | None
    item_shapes: list[_Shape | None]  # per view item after the axis


def _signed_angle(u: np.ndarray, v: np.ndarray) -> float:
    """Degrees from u to v, counter-clockwise on screen positive (image y points down), as evaluate() measures."""
    cross = u[0] * (-v[1]) - (-u[1]) * v[0]
    dot = u[0] * v[0] + u[1] * v[1]
    return math.degrees(math.atan2(cross, dot))


def _angle_sign(xy: np.ndarray) -> int:
    if not np.all(np.isfinite(xy)):
        return 0
    u, v = xy[1] - xy[0], xy[2] - xy[0]
    if not np.any(u) or not np.any(v):
        return 0
    a = _signed_angle(u, v)
    return 0 if a == 0 else (1 if a > 0 else -1)


def _unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.hypot(v[0], v[1]))
    return None if not math.isfinite(n) or n == 0 else v / n


def _finite(*pts: np.ndarray) -> bool:
    return all(bool(np.all(np.isfinite(p))) for p in pts)


def _first_line(error: Exception) -> str:
    lines = str(error).strip().splitlines()
    return lines[0][:200] if lines else type(error).__name__


def _qp(p: np.ndarray) -> QPointF:
    return QPointF(float(p[0]), float(p[1]))


def _arc(xy: np.ndarray) -> tuple[np.ndarray, float, float, float] | None:
    """Screen arc of an angle item (vertex, ray end, ray end): centre, radius, start and sweep in Qt degrees."""
    vertex, u, v = xy[0], xy[1] - xy[0], xy[2] - xy[0]
    lu, lv = float(np.hypot(*u)), float(np.hypot(*v))
    if lu == 0 or lv == 0 or not _finite(xy):
        return None
    sweep = _signed_angle(u, v)  # screen and image share the y-down convention; the body frame is a rotation
    start = math.degrees(math.atan2(-u[1], u[0]))
    r = min(max(0.6 * min(lu, lv), 24.0), 60.0)
    return vertex, r, start, sweep


def _arc_point(centre: np.ndarray, r: float, deg: float) -> np.ndarray:
    a = math.radians(deg)
    return centre + r * np.array([math.cos(a), -math.sin(a)])


def _arc_polyline(arc, n: int = 8) -> list[tuple[np.ndarray, np.ndarray]]:
    centre, r, start, sweep = arc
    pts = [_arc_point(centre, r, start + sweep * k / n) for k in range(n + 1)]
    return list(zip(pts[:-1], pts[1:]))


def _bracket(points: np.ndarray, away_from: np.ndarray, offset: float = 13.0) -> list[np.ndarray]:
    """A bracket beside a screen polyline, on the side away from ``away_from``, with ticks toward the line."""
    pts = [p for p in points if _finite(p)]
    if len(pts) < 2:
        return []
    d = _unit(pts[-1] - pts[0])
    if d is None:
        return []
    n = np.array([-d[1], d[0]])
    mid = np.mean(pts, axis=0)
    if _finite(away_from) and float(np.dot(mid - away_from, n)) < 0:
        n = -n
    side = [p + n * offset for p in pts]
    return [pts[0] + n * (offset - 6.0), *side, pts[-1] + n * (offset - 6.0)]


def _segment_distance(p: np.ndarray, segs: np.ndarray) -> float:
    """Smallest distance from p to the (N, 4) segments."""
    a, b = segs[:, :2], segs[:, 2:]
    ab = b - a
    n2 = np.einsum("ij,ij->i", ab, ab)
    t = np.where(n2 > 0, np.einsum("ij,ij->i", p - a, ab) / np.where(n2 > 0, n2, 1.0), 0.0)
    t = np.clip(t, 0.0, 1.0)
    q = a + ab * t[:, None]
    return float(np.min(np.hypot(*(q - p).T)))


def _arc_distance(p: np.ndarray, arc) -> float:
    centre, r, start, sweep = arc
    d = p - centre
    dist = float(np.hypot(*d))
    ang = math.degrees(math.atan2(-d[1], d[0]))
    rel = (ang - start) % 360.0 if sweep >= 0 else (start - ang) % 360.0
    if rel <= abs(sweep):
        return abs(dist - r)
    ends = (_arc_point(centre, r, start), _arc_point(centre, r, start + sweep))
    return min(float(np.hypot(*(p - e))) for e in ends)


def _rect_hits_segments(rect: QRectF, segs: np.ndarray) -> bool:
    """Whether any of the (N, 4) segments crosses or lies in the rectangle (vectorised Liang-Barsky clipping)."""
    if len(segs) == 0:
        return False
    x0, y0, x1, y1 = rect.left(), rect.top(), rect.right(), rect.bottom()
    px, py = segs[:, 0], segs[:, 1]
    dx, dy = segs[:, 2] - px, segs[:, 3] - py
    t0, t1 = np.zeros(len(segs)), np.ones(len(segs))
    ok = np.ones(len(segs), dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        for p, q in ((-dx, px - x0), (dx, x1 - px), (-dy, py - y0), (dy, y1 - py)):
            flat = p == 0
            ok &= ~(flat & (q < 0))
            r = q / np.where(flat, 1.0, p)
            t0 = np.where((p < 0) & ~flat, np.maximum(t0, r), t0)
            t1 = np.where((p > 0) & ~flat, np.minimum(t1, r), t1)
    return bool(np.any(ok & (t0 <= t1)))


def _tokens_of(text: str) -> set[str]:
    return set(_TOKEN.findall(text))


class FishSketch(QWidget):
    """The middle region of the Kinematics tab."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumSize(220, 220)
        self.setAutoFillBackground(False)
        self.setMouseTracking(True)

        self.pose_box = QComboBox()
        self.pose_box.addItem(EXAMPLE_LABEL)
        self.pose_box.setToolTip("Pose shown: the built-in example, or a ticked file at the trace cursor")
        self.member_spin = QSpinBox()
        self.member_spin.setRange(DEFAULT_MEMBER, DEFAULT_MEMBER)
        self.member_spin.setValue(DEFAULT_MEMBER)
        self.member_spin.setEnabled(False)
        self.member_spin.setToolTip("Family member shown")
        pose_label = QLabel("Sketch pose:")
        pose_label.setBuddy(self.pose_box)
        member_label = QLabel("Member:")
        member_label.setBuddy(self.member_spin)

        self.key_button = self._tool_button("Key", "Show or hide the key of the symbols")
        self.key_button.setCheckable(True)
        self.key_button.setChecked(True)
        self.zoom_out_button = self._tool_button("−", "Zoom out (or turn the mouse wheel)")
        self.zoom_in_button = self._tool_button("+", "Zoom in (or turn the mouse wheel)")
        self.fit_button = self._tool_button("Fit", "Fit the fish into view (or double-click the sketch)")

        self._bar = QWidget(self)
        rows = QVBoxLayout(self._bar)
        rows.setContentsMargins(4, 4, 4, 0)
        rows.setSpacing(2)
        first = QHBoxLayout()
        first.addWidget(pose_label)
        first.addWidget(self.pose_box, 1)
        second = QHBoxLayout()
        second.addWidget(member_label)
        second.addWidget(self.member_spin)
        second.addStretch(1)
        for button in (self.key_button, self.zoom_out_button, self.zoom_in_button, self.fit_button):
            second.addWidget(button)
        rows.addLayout(first)
        rows.addLayout(second)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._bar)
        layout.addStretch(1)

        self._variable_set = VariableSet.default()
        self._compiled: CompiledSet = compile_variable_set(self._variable_set)
        self._selected: str | None = None
        self._entries: list[PoseFileEntry] = []  # ticked, with a frame rate: pose_box item i + 1
        self._cursor: int | None = None
        self._tracks: dict[Path, tuple[tuple, object]] = {}  # path -> (key, PoseTrack), like PreviewEvaluator
        self._evaluations: dict[tuple, object] = {}  # (sub-set, track key, fps, window, block) -> Evaluation
        self._view: _View | None = None
        self._zoom = 1.0
        self._pan = np.zeros(2)
        self._scene_cache: tuple[tuple, _Scene] | None = None
        self._hover_shape: tuple[str, int] | None = None  # (name, priority) of the shape pointed at on the fish
        self._hover_entry: str | None = None  # key entry pointed at
        self._hover_key: str | None = None  # key entry highlighted
        self._key_collapsed = False  # the key shows only its "Key ▸" header
        self._drag: QPointF | None = None

        self.pose_box.currentIndexChanged.connect(self._stale)
        self.member_spin.valueChanged.connect(self._stale)
        self.key_button.toggled.connect(self._restyle)
        self.zoom_in_button.clicked.connect(self.zoom_in)
        self.zoom_out_button.clicked.connect(self.zoom_out)
        self.fit_button.clicked.connect(self.fit)

    @staticmethod
    def _tool_button(text: str, tip: str) -> QToolButton:
        button = QToolButton()
        button.setText(text)
        button.setToolTip(tip)
        button.setAutoRaise(False)
        return button

    # --- public seams --------------------------------------------------------------------------------------------

    def set_variable_set(self, variable_set: VariableSet) -> None:
        self._variable_set = variable_set
        try:
            self._compiled = compile_variable_set(variable_set)
        except Exception:  # a checker bug must never reach Qt  # noqa: BLE001
            self._compiled = compile_variable_set(VariableSet.default())
        self._update_spinner(reset=not self.member_spin.isEnabled())
        self._stale()

    def set_selected(self, name: str | None) -> None:
        changed = name != self._selected
        self._selected = name
        self._update_spinner(reset=changed)
        self._stale()

    def set_entries(self, entries: Sequence[PoseFileEntry]) -> None:
        wanted = [e for e in entries if e.ticked and e.fps is not None and Path(e.path).is_file()]
        current = self._current_entry()
        labels: list[str] = []
        for e in wanted:
            base = e.video_id or Path(e.path).stem
            n = sum(1 for other in wanted[: len(labels)] if (other.video_id or Path(other.path).stem) == base)
            labels.append(base if n == 0 else f"{base} ({n + 1})")
        keep = 0
        if current is not None:
            keep = next((i + 1 for i, e in enumerate(wanted) if Path(e.path) == Path(current.path)), 0)
        self.pose_box.blockSignals(True)
        self.pose_box.clear()
        self.pose_box.addItem(EXAMPLE_LABEL)
        for label in labels:
            self.pose_box.addItem(label)
        self.pose_box.setCurrentIndex(keep)
        self.pose_box.blockSignals(False)
        self._entries = wanted
        paths = {Path(e.path) for e in wanted}
        self._tracks = {p: v for p, v in self._tracks.items() if p in paths}
        self._stale()

    def set_cursor_frame(self, frame: int) -> None:
        self._cursor = int(frame)
        self._stale()

    def drawn_items(self) -> list[DrawnItem]:
        return list(self._current().items)

    def pose_xy(self) -> np.ndarray:
        return self._current().pose.copy()

    def shown_frame(self) -> int | None:
        return self._current().frame

    def to_screen(self, xy: np.ndarray) -> np.ndarray:
        view = self._current()
        xy = np.asarray(xy, dtype=float)
        scale = self._scale(view) * self._zoom
        centre = np.array([self.width() / 2.0, self.height() / 2.0]) + self._pan
        return centre + scale * ((xy - view.origin) @ view.rotation.T)

    def value_text(self) -> str:
        return self._current().value_text

    # zoom and pan

    def zoom(self) -> float:
        return self._zoom

    def zoom_in(self) -> None:
        self._zoom_about(self._centre(), ZOOM_STEP)

    def zoom_out(self) -> None:
        self._zoom_about(self._centre(), 1.0 / ZOOM_STEP)

    def fit(self) -> None:
        self._zoom = 1.0
        self._pan = np.zeros(2)
        self._restyle()

    # key, hover and labels

    def key_entries(self) -> list[tuple[str, str]]:
        """(symbol, meaning) of every key entry, in the key's order."""
        return list(KEY_ENTRIES)

    def key_collapsed(self) -> bool:
        return self._key_collapsed

    def set_key_collapsed(self, collapsed: bool) -> None:
        """Collapse the key to its "Key ▸" header, or expand it again ("Key ▾")."""
        if collapsed != self._key_collapsed:
            self._key_collapsed = collapsed
            self._restyle()

    def key_header_rect(self) -> QRectF:
        """The clickable "Key ▾" / "Key ▸" header (an empty rect while the key is hidden)."""
        box = self._scene().key_box
        if box is None:
            return QRectF()
        return QRectF(box.left(), box.top(), box.width(), self._key_header_height())

    def _key_header_height(self) -> float:
        bold = QFont(self._small_font())
        bold.setBold(True)
        return QFontMetricsF(bold).height() + 6

    def key_rect(self, symbol: str | None = None) -> QRectF:
        """Where the key entry sits in the widget (an empty rect while the key is hidden or collapsed); with no
        symbol, the whole key box, which is just the header while collapsed."""
        if symbol is None:
            box = self._scene().key_box
            return QRectF(box) if box is not None else QRectF()
        return next((QRectF(r) for s, _, r in self._scene().key_rows if s == symbol), QRectF())

    def hover_at(self, pos: QPointF) -> str | None:
        """Point at a widget position, as the mouse does: returns the name under it (a drawn item, or a key entry's
        symbol) and highlights the matching key entry or items on the fish."""
        scene = self._scene()
        p = np.array([pos.x(), pos.y()], dtype=float)
        entry = self._key_entry_at(scene, pos)
        shape = None if entry is not None or self._in_key(scene, pos) else self._shape_at(scene, p)
        state = ((shape.name, shape.priority) if shape else None, entry, entry if entry is not None else (shape.key if shape else None))
        if state != (self._hover_shape, self._hover_entry, self._hover_key):
            self._hover_shape, self._hover_entry, self._hover_key = state
            self.update()
        return entry if entry is not None else (shape.name if shape else None)

    def tooltip_at(self, pos: QPointF) -> str | None:
        """The tooltip shown when pointing at a widget position: "name – meaning", or None."""
        scene = self._scene()
        entry = self._key_entry_at(scene, pos)
        if entry is not None:
            return f"{entry} – {dict(KEY_ENTRIES)[entry]}"
        if self._in_key(scene, pos):
            return None
        shape = self._shape_at(scene, np.array([pos.x(), pos.y()], dtype=float))
        return shape.tip if shape else None

    def highlighted_key(self) -> str | None:
        return self._hover_key

    def highlighted_on_fish(self) -> list[str]:
        """Names of the drawn things currently highlighted on the fish."""
        return [s.name for s in self._highlighted(self._scene())]

    def label_rects(self) -> list[QRectF]:
        return [QRectF(lb.rect) for lb in self._scene().labels]

    def label_texts(self) -> list[str]:
        return [lb.text for lb in self._scene().labels]

    # --- state -----------------------------------------------------------------------------------------------------

    def _stale(self, *_args) -> None:
        self._view = None
        self._scene_cache = None
        self.update()

    def _restyle(self, *_args) -> None:
        self._scene_cache = None
        self.update()

    def _current(self) -> _View:
        if self._view is None:
            self._view = self._compute()
        return self._view

    def _centre(self) -> QPointF:
        return QPointF(self.width() / 2.0, self.height() / 2.0)

    def _zoom_about(self, pos: QPointF, factor: float) -> None:
        new = min(max(self._zoom * factor, _ZOOM_MIN), _ZOOM_MAX)
        f = new / self._zoom
        if f == 1.0:
            return
        p = np.array([pos.x(), pos.y()]) - np.array([self.width() / 2.0, self.height() / 2.0])
        self._pan = f * (self._pan - p) + p  # the point under ``pos`` stays put
        self._zoom = new
        self._restyle()

    def _current_entry(self) -> PoseFileEntry | None:
        i = self.pose_box.currentIndex()
        return self._entries[i - 1] if 1 <= i <= len(self._entries) else None

    def _check(self, name: str | None):
        if name is None:
            return None
        return next((c for c in self._compiled.checks if c.name == name), None)

    def _update_spinner(self, reset: bool) -> None:
        check = self._check(self._selected)
        members = tuple(check.members) if check is not None else ()
        self.member_spin.blockSignals(True)
        if members:
            self.member_spin.setRange(min(members), max(members))
            if reset:
                self.member_spin.setValue(DEFAULT_MEMBER)
        self.member_spin.setEnabled(bool(members))
        self.member_spin.blockSignals(False)

    def _column(self) -> str | None:
        check = self._check(self._selected)
        if check is None:
            return None
        if check.members:
            return f"{check.name}_{self.member_spin.value()}"
        return check.name

    def _group(self) -> tuple[str, str, int, int] | None:
        """(function, family, first, last member) when the selected row is mean/sum over a family range."""
        check = self._check(self._selected)
        row = self._compiled.rows.get(check.name) if check is not None and check.ok else None
        if row is None:
            return None
        expr = row.parsed.expr
        if not (isinstance(expr, Call) and expr.func in ("mean", "sum") and len(expr.args) == 1):
            return None
        rng = expr.args[0]
        if not isinstance(rng, RangeRef) or rng.name not in self._compiled.rows:
            return None
        bounds = []
        for idx in (rng.lo, rng.hi):
            if idx.var is None:
                bounds.append(idx.offset)
            elif row.members and idx.var == row.parsed.family_var:
                bounds.append(self.member_spin.value() + idx.offset)
            else:
                return None
        return expr.func, rng.name, bounds[0], bounds[1]

    def _mentioned(self) -> set[str]:
        """Names the selected row's formula (and the non-pinned rows it builds on) writes."""
        rows, pinned = self._compiled.rows, {d.text.split("=")[0].strip() for d in self._variable_set.definitions
                                             if d.pinned}  # fmt: skip
        check = self._check(self._selected)
        stack = [check.name] if check is not None and check.name in rows else []
        seen: set[str] = set()
        tokens: set[str] = set()
        while stack:
            name = stack.pop()
            if name in seen or name in pinned or name not in rows:
                continue
            seen.add(name)
            tokens |= _tokens_of(rows[name].parsed.text)
            stack.extend(rows[name].deps)
        return tokens

    def _track(self, entry: PoseFileEntry):
        path = Path(entry.path)
        stat = path.stat()
        key = (path, entry.likelihood_cutoff, stat.st_mtime_ns, stat.st_size)
        cached = self._tracks.get(path)
        if cached is not None and cached[0] == key:
            return cached[1]
        track = read_pose_file(path, entry.likelihood_cutoff)
        self._tracks[path] = (key, track)
        return track

    def _needed_set(self) -> VariableSet:
        """The pinned rows, the selected row and every row they depend on, in table order. Each column depends only
        on its dependencies, so these columns evaluate to the same values as in the whole set."""
        defs = self._variable_set.definitions
        checks = self._compiled.checks
        if len(checks) != len(defs):  # the set failed to compile (see set_variable_set): evaluate it whole
            return self._variable_set
        rows = self._compiled.rows
        stack = [c.name for d, c in zip(defs, checks) if d.pinned and c.ok]
        check = self._check(self._selected)
        if check is not None and check.ok:
            stack.append(check.name)
        wanted: set[str] = set()
        while stack:
            name = stack.pop()
            if name in wanted or name not in rows:
                continue
            wanted.add(name)
            stack.extend(rows[name].deps)
        keep, taken = [], set()
        for d, c in zip(defs, checks):
            if d.pinned:
                keep.append(d)
            elif c.ok and c.name in wanted and c.name not in taken:
                keep.append(d)
                taken.add(c.name)
        return VariableSet(tuple(keep))

    def _evaluation(self, track, track_key, fps: float, window, row: int):
        """(Evaluation, index of ``row`` in its geometry) for the needed rows, with geometry for the block of
        GEOMETRY_BLOCK track rows holding ``row``; cached."""
        block = row // GEOMETRY_BLOCK
        needed = self._needed_set()
        key = (needed, track_key, fps, window, block)
        ev = self._evaluations.pop(key, None)
        if ev is None:
            frames = np.asarray(track.frames)
            lo = block * GEOMETRY_BLOCK
            geometry_frames = tuple(int(f) for f in frames[lo : lo + GEOMETRY_BLOCK])
            ev = evaluate(needed, track, fps, window, geometry_frames=geometry_frames)
        self._evaluations[key] = ev  # most recently used last
        while len(self._evaluations) > _CACHE_SIZE:
            del self._evaluations[next(iter(self._evaluations))]
        return ev, row - block * GEOMETRY_BLOCK

    def _compute(self) -> _View:
        entry = self._current_entry()
        message = ""
        track, fps, window, frame, track_key = None, _EXAMPLE_FPS, None, None, "example"
        if entry is not None:
            label = self.pose_box.currentText()
            try:
                track = self._track(entry)
                if len(track.frames) == 0:
                    raise ValueError("the file has no frames")
            except Exception as error:  # a garbage file can raise any library error  # noqa: BLE001
                track, message = None, f"Couldn't read {label}: {_first_line(error)}"
            else:
                fps, window = float(entry.fps), entry.window
                track_key = self._tracks[Path(entry.path)][0]
                frames = np.asarray(track.frames)
                target = int(frames[0]) if self._cursor is None else self._cursor
                frame = int(frames[int(np.argmin(np.abs(frames - target)))])
        if track is None:
            track, frame, track_key = example_pose(), None, "example"
        row = 0 if frame is None else int(np.flatnonzero(np.asarray(track.frames) == frame)[0])
        pose = np.array(track.xy[row], dtype=float)

        column = self._column()
        gi = 0
        try:
            ev, gi = self._evaluation(track, track_key, fps, window, row)
        except Exception as error:  # the sketch must never raise into Qt  # noqa: BLE001
            ev, message = None, message or f"Couldn't evaluate: {_first_line(error)}"

        axis_xy = None
        if ev is not None:
            vref = ev.geometry.get("v_ref", ())
            axis = next((g for g in vref if g.kind == "vector" and g.label == "v_ref"), None)
            axis = axis or next((g for g in vref if g.kind == "vector"), None)
            if axis is not None:
                axis_xy = np.array(axis.xy[gi], dtype=float)
        if axis_xy is None:  # v_ref itself doesn't evaluate: the default reference frame
            mid = pose[[_EYE_L, _EYE_R]].mean(axis=0)
            axis_xy = np.stack([pose[_SB], mid])
        items = [DrawnItem("axis", axis_xy, "v_ref", role="reference")]
        display = ["v_ref"]
        value_text = ""
        group = self._group() if ev is not None and column is not None else None
        group_side = None
        if ev is not None and column is not None:
            reference = self._reference_pieces(ev)
            mentioned = self._mentioned()
            if group is None:
                check = self._check(self._selected)
                row_c = self._compiled.rows.get(check.name) if check is not None and check.members else None
                var = row_c.parsed.family_var if row_c is not None else None
                member = self.member_spin.value()
                self._add_items(items, display, ev.geometry.get(column, ()), gi, column, reference, mentioned,
                                lambda label: member_text(label, var, member), keep_raw=True)  # fmt: skip
            else:
                group_side = self._add_group(items, display, ev, gi, column, group, pose, reference, mentioned)
            value = None
            if column in ev.traces:
                value = float(ev.traces[column][row])
            elif column in ev.summaries:
                value = float(ev.summaries[column])
            if value is not None:
                unit = ev.units.get(column, "")
                value_text = f"{column} = {value:.1f}" + ("" if unit in ("", "1") else f" {unit}")

        origin, rotation = self._body_frame(pose, axis_xy)
        dists = np.hypot(*(pose - origin).T)
        dists = dists[np.isfinite(dists)]
        extent = float(dists.max()) if dists.size and dists.max() > 0 else 1.0
        return _View(
            pose=pose,
            frame=frame,
            items=items,
            value_text=value_text,
            origin=origin,
            rotation=rotation,
            extent=extent,
            column=column,
            display=display,
            group=group is not None,
            group_side=group_side,
            message=message,
        )

    def _reference_pieces(self, ev) -> set[tuple[str, str]]:
        """(kind, label) of everything the pinned reference-frame rows draw."""
        out: set[tuple[str, str]] = set()
        for d, c in zip(self._variable_set.definitions, self._compiled.checks):
            if d.pinned and c.ok:
                out |= {(g.kind, g.label) for g in ev.geometry.get(c.name, ())}
        return out

    @staticmethod
    def _role(kind: str, label: str, shown: str, column: str, reference, mentioned) -> str:
        if label == column:
            return "value"
        if (kind, label) in reference and shown not in mentioned:
            return "reference"
        return "component"

    def _add_items(self, items, display, geometry, gi, column, reference, mentioned, show, keep_raw) -> None:
        """Append the evaluation's items, deduplicated by (kind, shown name); ``keep_raw`` keeps the evaluation's
        label in the DrawnItem (the #22 contract) and dedupes by it."""
        seen = {(i.kind, i.label if keep_raw else d) for i, d in zip(items, display)}
        for g in geometry:
            shown = show(g.label)
            label = g.label if keep_raw else shown
            if (g.kind, label) in seen:
                continue
            seen.add((g.kind, label))
            xy = np.array(g.xy[gi], dtype=float)
            role = self._role(g.kind, g.label, shown, column, reference, mentioned)
            if g.kind == "angle":
                item = DrawnItem("angle", xy, label, sign=_angle_sign(xy), role=role)
            elif g.kind == "projection":
                item = DrawnItem("projection", xy, label, dashed=True, right_angle_mark=True, role=role)
            else:
                item = DrawnItem(g.kind, xy, label, role=role)
            items.append(item)
            display.append(shown)

    def _add_group(self, items, display, ev, gi, column, group, pose, reference, mentioned) -> np.ndarray:
        """Append the members' pieces, the tail range and the group element; return the point (original pixels) the
        group bracket keeps away from: the middle of the members' pieces, so the bracket doesn't cover them."""
        func, family, lo, hi = group
        first = len(items)
        fam_row = self._compiled.rows.get(family)
        var = fam_row.parsed.family_var if fam_row is not None else None
        for k in range(lo, hi + 1):
            geometry = ev.geometry.get(f"{family}_{k}", ())
            self._add_items(items, display, geometry, gi, column, reference, mentioned,
                            lambda label, k=k: member_text(label, var, k), keep_raw=False)  # fmt: skip
        member_pts = [i.xy for i in items[first:] if i.role == "component"]
        member_pts = np.concatenate(member_pts) if member_pts else pose
        member_pts = member_pts[np.all(np.isfinite(member_pts), axis=1)]
        side = member_pts.mean(axis=0) if len(member_pts) else np.full(2, np.nan)
        tail = [_SB if k == 0 else _TAIL[k - 1] for k in range(max(lo, 0), min(hi, 9) + 1)]
        name = group_label(func, family, lo, hi)
        if tail:
            xy = pose[tail]
            ends = [KEYPOINT_NAMES[tail[0]], KEYPOINT_NAMES[tail[-1]]]
            range_name = ends[0] if len(tail) == 1 else f"{ends[0]}…{ends[1]}"
            items.append(DrawnItem("range", xy, range_name, role="component"))
            display.append(range_name)
        else:  # the family isn't indexed along the tail: the members' pieces stand for the range
            pts = [i.xy for i in items[1:] if np.all(np.isfinite(i.xy))]
            xy = np.mean(np.concatenate(pts), axis=0)[None] if pts else pose[[_SB]]
        items.append(DrawnItem("group", np.array(xy, dtype=float), name, role="value"))
        display.append(name)
        return side

    @staticmethod
    def _body_frame(pose: np.ndarray, axis_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Origin = the swim bladder (else the mean of the visible keypoints); rotation turns v_ref to screen-up."""
        origin = pose[_SB]
        if not _finite(origin):
            ok = np.all(np.isfinite(pose), axis=1)
            origin = pose[ok].mean(axis=0) if ok.any() else np.zeros(2)
        direction = _unit(axis_xy[1] - axis_xy[0]) if _finite(axis_xy) else None
        if direction is None and _finite(pose[_EYE_L], pose[_EYE_R], pose[_SB]):
            direction = _unit(pose[[_EYE_L, _EYE_R]].mean(axis=0) - pose[_SB])
        if direction is None:
            return np.array(origin, dtype=float), np.eye(2)
        phi = -math.pi / 2 - math.atan2(direction[1], direction[0])
        c, s = math.cos(phi), math.sin(phi)
        return np.array(origin, dtype=float), np.array([[c, -s], [s, c]])

    def _scale(self, view: _View) -> float:
        """Pixels per original pixel at "Fit": the largest scale at which the fish, with the swim bladder at the
        widget centre, still lies inside the free drawing area (below the control bar, right of the key)."""
        w, h = float(self.width()), float(self.height())
        cx, cy = w / 2.0, h / 2.0
        left_bound = 0.0
        if self.key_button.isChecked():
            left_bound = 6.0 + (70.0 if self._key_collapsed else min(240.0, max(150.0, w * 0.42)))
        room = {  # direction -> free distance from the centre
            "up": cy - self._bar_bottom() - 6.0 - _MARGIN / 2,
            "down": h - cy - _MARGIN / 2,
            "left": cx - left_bound - _MARGIN / 2,
            "right": w - cx - _MARGIN / 2,
        }
        rel = (view.pose - view.origin) @ view.rotation.T
        ext = {
            "up": float(max(-rel[:, 1].min(), 0.0)), "down": float(max(rel[:, 1].max(), 0.0)),
            "left": float(max(-rel[:, 0].min(), 0.0)), "right": float(max(rel[:, 0].max(), 0.0)),
        }  # fmt: skip
        scales = [max(room[d], 10.0) / e for d, e in ext.items() if e > 1e-9]
        if not scales:
            return max(min(w, h) / 2.0 - _MARGIN, 10.0) / view.extent
        return min(scales)

    # --- scene: screen geometry, hover targets, key and labels ---------------------------------------------------

    def drawing_rect(self) -> QRectF:
        """The part of the widget below the control bar, where the sketch is drawn."""
        top = float(max(self._bar.geometry().bottom() + 1, 0))
        return QRectF(0.0, top, float(self.width()), max(float(self.height()) - top, 0.0))

    def _bar_bottom(self) -> float:
        return 4.0 + float(self._bar.sizeHint().height())

    def _small_font(self) -> QFont:
        font = QFont(self.font())
        font.setPointSizeF(max(font.pointSizeF() - 1, 7))
        return font

    def _scene(self) -> _Scene:
        view = self._current()
        key = (id(view), self._zoom, float(self._pan[0]), float(self._pan[1]), self.width(), self.height(),
               self.key_button.isChecked(), self._key_collapsed)  # fmt: skip
        if self._scene_cache is None or self._scene_cache[0] != key:
            self._scene_cache = (key, self._build_scene(view))
        return self._scene_cache[1]

    def _build_scene(self, view: _View) -> _Scene:
        shapes: list[_Shape] = []
        pose = self.to_screen(view.pose)
        for a, b in SKELETON:
            p, q = pose[_KP_INDEX[a]], pose[_KP_INDEX[b]]
            if _finite(p, q):
                shapes.append(_Shape("skeleton", "", None, 9, segments=[(p, q)], hoverable=False))
        for kp, p in zip(KEYPOINT_NAMES, pose):
            if _finite(p):
                tip = f"{kp} – {meaning(kp)}" + (" (also the reference frame's origin)" if kp == "p_sb" else "")
                shapes.append(_Shape(kp, tip, key_for(kp), _PRIORITY["keypoint"], dots=[(p, 3.5)]))
        self._reference_shapes(view, shapes)
        item_shapes = [self._item_shape(view, item, shown, pose) for item, shown in zip(view.items[1:], view.display[1:])]
        shapes.extend(s for s in item_shapes if s is not None)
        key_rows, key_box = self._layout_key()
        labels = self._place_labels(view, shapes, item_shapes, key_box)
        return _Scene(shapes, labels, key_rows, key_box, item_shapes)

    def _reference_shapes(self, view: _View, shapes: list[_Shape]) -> None:
        xy = self.to_screen(view.items[0].xy)
        if not _finite(xy):
            return
        start, tip = xy[0], xy[1]
        d = _unit(tip - start)
        reach = 4.0 * (self.width() + self.height()) + float(np.hypot(*self._pan))
        segs = [(start, tip)] + ([(tip, start + d * reach)] if d is not None else [])
        shapes.append(_Shape("v_ref", f"v_ref – {meaning('v_ref')}", "v_ref", _PRIORITY["reference"], segments=segs))
        if d is not None:
            shapes.append(_Shape("v_inv", f"v_inv – {meaning('v_inv')}", "v_inv", _PRIORITY["reference"],
                                 segments=[(start, start - d * reach)]))  # fmt: skip
        shapes.append(_Shape("origin", "", "origin", 9, dots=[(start, 5.0)], hoverable=False, ghost=True))
        shapes.append(_Shape("p_t[0]", "", "p_t[0]", 9, dots=[(start, 7.0)], hoverable=False, ghost=True))
        shapes.append(_Shape("p_t[-1]", "", "p_t[-1]", 9, dots=[(tip, 7.0)], hoverable=False, ghost=True))

    def _item_shape(self, view: _View, item: DrawnItem, shown: str, pose: np.ndarray) -> _Shape | None:
        xy = self.to_screen(item.xy)
        column = view.column or ""
        word = _KIND_WORDS.get(item.kind, item.kind)
        if item.role == "value":
            owner = self._selected or column
            tip = f"{shown} – the value of {owner}" if item.kind == "group" else f"{shown} – the selected value ({word})"
        elif item.role == "reference":
            tip = f"{shown} – {meaning(shown) or word}, part of the reference frame"
        else:
            what = "the tail range" if item.kind == "range" else (meaning(shown) or word)
            tip = f"{shown} – {what}, part of {self._selected or column}"
        shape = _Shape(shown, tip, key_for(shown), _PRIORITY[item.role])
        if item.kind == "vector" or item.kind == "projection":
            if _finite(xy):
                shape.segments.append((xy[0], xy[1]))
        elif item.kind == "point":
            if _finite(xy):
                shape.dots.append((xy[0], 6.5 if shown in KEYPOINT_NAMES else 4.0))
        elif item.kind == "angle":
            arc = _arc(xy)
            if arc is not None:
                shape.arcs.append(arc)
        elif item.kind == "range":
            pts = [p for p in xy if _finite(p)]
            shape.segments.extend(zip(pts[:-1], pts[1:]))
            if len(pts) == 1:
                shape.dots.append((pts[0], 6.0))
        elif item.kind == "group":
            bracket = self._group_bracket(view, xy)
            if bracket:
                shape.segments.extend(zip(bracket[:-1], bracket[1:]))
            elif len(xy) and _finite(xy[0]):
                shape.dots.append((xy[0], 10.0))
        if not (shape.segments or shape.dots or shape.arcs):
            return None
        return shape

    @staticmethod
    def _anchor(shape: _Shape) -> np.ndarray:
        if shape.arcs:
            centre, r, start, sweep = shape.arcs[0]
            return _arc_point(centre, r, start + sweep / 2)
        if shape.segments:
            pts = [p for seg in shape.segments for p in seg]
            if len(shape.segments) == 1:
                return (shape.segments[0][0] + shape.segments[0][1]) / 2
            return pts[len(pts) // 2]
        return shape.dots[0][0]

    def _layout_key(self) -> tuple[list[tuple[str, str, QRectF]], QRectF | None]:
        if not self.key_button.isChecked():
            return [], None
        font = self._small_font()
        metrics = QFontMetricsF(font)
        bold = QFont(font)
        bold.setBold(True)
        bold_metrics = QFontMetricsF(bold)
        sym_w = max(bold_metrics.horizontalAdvance(s) for s, _ in KEY_ENTRIES) + 12
        width = min(240.0, max(150.0, self.width() * 0.42))
        text_w = max(width - sym_w - 12, 40.0)
        x, y = 6.0, self._bar_bottom() + 6.0
        if self._key_collapsed:
            return [], QRectF(x, y, bold_metrics.horizontalAdvance("Key ▸") + 16, self._key_header_height())
        rows = []
        top = y + bold_metrics.height() + 4  # the "Key" heading
        for s, m in KEY_ENTRIES:
            h = metrics.boundingRect(QRectF(0, 0, text_w, 1000), Qt.TextWordWrap, m).height()
            rows.append((s, m, QRectF(x + 4, top, width - 8, max(h, metrics.height()) + 1)))
            top += max(h, metrics.height()) + 3
        return rows, QRectF(x, y, width, top - y + 3)

    @staticmethod
    def _in_key(scene: _Scene, pos: QPointF) -> bool:
        return scene.key_box is not None and scene.key_box.contains(pos)

    @staticmethod
    def _key_entry_at(scene: _Scene, pos: QPointF) -> str | None:
        return next((s for s, _, r in scene.key_rows if r.contains(pos)), None)

    @staticmethod
    def _shape_at(scene: _Scene, p: np.ndarray) -> _Shape | None:
        best, best_score = None, math.inf
        for shape in scene.shapes:
            if not shape.hoverable:
                continue
            d = math.inf
            if shape.segments:
                d = min(d, _segment_distance(p, np.array([[*a, *b] for a, b in shape.segments], dtype=float)))
            for arc in shape.arcs:
                d = min(d, _arc_distance(p, arc))
            for centre, radius in shape.dots:
                d = min(d, max(float(np.hypot(*(p - centre))) - radius, 0.0))
            if d <= _HOVER_TOLERANCE and d + 2.0 * shape.priority < best_score:
                best, best_score = shape, d + 2.0 * shape.priority
        return best

    def _highlighted(self, scene: _Scene) -> list[_Shape]:
        if self._hover_entry is not None:
            return [s for s in scene.shapes if s.key == self._hover_entry]
        if self._hover_shape is not None:
            return [s for s in scene.shapes if s.hoverable and (s.name, s.priority) == self._hover_shape][:1]
        return []

    def _label_requests(self, view: _View, item_shapes: list) -> list[tuple[str, np.ndarray | None, bool]]:
        """(text, screen anchor or None for the corner, boxed) of every label, value first."""
        out: list[tuple[str, np.ndarray | None, bool]] = []
        value_anchor = None
        for item, shown, shape in zip(view.items[1:], view.display[1:], item_shapes):
            if item.role != "value" or shape is None:
                continue
            value_anchor = self._anchor(shape)
            if view.group or not view.value_text:
                out.append((shown, value_anchor, False))
        if view.value_text:
            out.insert(0, (view.value_text, value_anchor, True))
        if view.group:
            return out
        for item, shown, shape in zip(view.items[1:], view.display[1:], item_shapes):
            if item.role != "component" or shown in KEYPOINT_NAMES or shape is None:
                continue
            if any(t == shown for t, _, _ in out):
                continue
            out.append((shown, self._anchor(shape), False))
        return out

    def _place_labels(self, view: _View, shapes: list[_Shape], item_shapes: list, key_box) -> list[_Label]:
        """Greedy placement: about 8 offsets around the anchor; the first that overlaps no other label or drawn
        segment wins, else push outward (with a thin leader line), dropping the segment rule last."""
        requests = self._label_requests(view, item_shapes)
        if not requests:
            return []
        segs = []
        for s in shapes:
            if s.ghost:
                continue
            segs.extend([*a, *b] for a, b in s.segments)
            for arc in s.arcs:
                segs.extend([*a, *b] for a, b in _arc_polyline(arc))
        segs_arr = np.array(segs, dtype=float).reshape(-1, 4)
        segs_arr = segs_arr[np.all(np.isfinite(segs_arr), axis=1)]
        top = self._bar_bottom() + 2
        bounds = QRectF(2, top, max(self.width() - 4, 1), max(self.height() - top - 2, 1))
        taken = [key_box] if key_box is not None else []
        font, bold = self._small_font(), QFont(self.font())
        bold.setBold(True)
        placed: list[_Label] = []
        for text, anchor, boxed in requests:
            metrics = QFontMetricsF(bold if boxed else font)
            w, h = metrics.horizontalAdvance(text) + 8, metrics.height() + 2
            color = QColor(ROLE_COLORS["value"]) if boxed else QColor(ROLE_COLORS["value"]).lighter(120)
            if anchor is None or not _finite(anchor):  # no drawn value: the bottom-left corner
                anchor = np.array([8.0, self.height() - 12.0 - h])
            rect, leader = self._place_one(anchor, w, h, segs_arr, taken + [lb.rect for lb in placed], bounds)
            placed.append(_Label(text, rect, anchor, color, boxed, leader))
        return placed

    @staticmethod
    def _candidate(anchor: np.ndarray, w: float, h: float, gap: float, dx: int, dy: int) -> QRectF:
        x = anchor[0] + gap if dx > 0 else anchor[0] - gap - w if dx < 0 else anchor[0] - w / 2
        y = anchor[1] + gap if dy > 0 else anchor[1] - gap - h if dy < 0 else anchor[1] - h / 2
        return QRectF(float(x), float(y), w, h)

    def _place_one(self, anchor, w, h, segs, taken, bounds) -> tuple[QRectF, bool]:
        def free(rect: QRectF) -> bool:
            return not any(rect.intersects(t) for t in taken)

        passes = (
            (range(0, 6), True, True),  # no label, no segment, inside the widget
            (range(0, 40), False, True),  # no label, inside the widget
            (range(0, 400), False, False),  # no label: always succeeds far enough out
        )
        for rings, avoid_segments, inside in passes:
            for ring in rings:
                gap = 5.0 + 11.0 * ring
                for dx, dy in _DIRECTIONS:
                    rect = self._candidate(anchor, w, h, gap, dx, dy)
                    if inside and not bounds.contains(rect):
                        continue
                    if not free(rect) or (avoid_segments and _rect_hits_segments(rect, segs)):
                        continue
                    return rect, ring > 0
        rect = self._candidate(anchor, w, h, 5.0 + 11.0 * 400 + sum(t.width() + t.height() for t in taken), 1, 1)
        return rect, True

    # --- mouse -----------------------------------------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton and self.key_header_rect().contains(event.position()):
            self.set_key_collapsed(not self._key_collapsed)
            event.accept()
        elif event.button() == Qt.LeftButton:
            self._drag = event.position()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        try:
            self._mouse_move(event)
        except Exception:  # an event handler must never raise into Qt  # noqa: BLE001
            pass

    def _mouse_move(self, event) -> None:
        pos = event.position()
        if self._drag is not None and event.buttons() & Qt.LeftButton:
            delta = pos - self._drag
            self._drag = pos
            self._pan = self._pan + np.array([delta.x(), delta.y()])
            self._restyle()
            return
        self.hover_at(pos)
        tip = self.tooltip_at(pos)
        if tip:
            QToolTip.showText(event.globalPosition().toPoint(), tip, self)
        else:
            QToolTip.hideText()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        self.fit()
        event.accept()

    def wheelEvent(self, event) -> None:  # noqa: N802
        try:
            steps = event.angleDelta().y() / 120.0
            if steps == 0:
                event.ignore()
                return
            self._zoom_about(event.position(), ZOOM_STEP**steps)
        except Exception:  # an event handler must never raise into Qt  # noqa: BLE001
            pass
        event.accept()

    def leaveEvent(self, event) -> None:  # noqa: N802
        if (self._hover_shape, self._hover_entry, self._hover_key) != (None, None, None):
            self._hover_shape = self._hover_entry = self._hover_key = None
            self.update()
        super().leaveEvent(event)

    # --- painting --------------------------------------------------------------------------------------------------

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.fillRect(self.rect(), self.palette().window())  # the control bar follows the app theme
            canvas = QRectF(0.0, min(self._bar_bottom(), float(self.height())), float(self.width()), float(self.height()))
            painter.fillRect(canvas, QColor("white"))  # only the drawing area is white
            view = self._current()
            scene = self._scene()
            self._paint_fish(painter, self.to_screen(view.pose))
            self._paint_range(painter, view)
            for shape in self._highlighted(scene):
                self._paint_halo(painter, shape)
            self._paint_reference(painter, view)
            self._paint_items(painter, view)
            self._paint_ghosts(painter, scene)
            self._paint_labels(painter, scene)
            self._paint_key(painter, scene)
            if view.message:
                painter.setPen(QColor("#b00020"))
                painter.drawText(QRectF(8, self.height() - 40, self.width() - 16, 36), Qt.TextWordWrap, view.message)
        except Exception:  # painting must never raise into Qt  # noqa: BLE001
            pass
        finally:
            painter.end()

    def _paint_fish(self, painter: QPainter, pose: np.ndarray) -> None:
        line = QColor(BODY_COLOR)
        eye_l, eye_r, sb = pose[_EYE_L], pose[_EYE_R], pose[_SB]
        if _finite(eye_l, eye_r, sb):
            mid = (eye_l + eye_r) / 2
            w0 = float(np.hypot(*(eye_l - eye_r))) / 2
            up = _unit(mid - sb)
            if up is None:
                up = np.array([0.0, -1.0])
            if w0 < 1.0:
                w0 = max(0.3 * float(np.hypot(*(mid - sb))), 3.0)
            tail = []
            for k in _TAIL:
                if not _finite(pose[k]):
                    break
                tail.append(pose[k])
            spine = [mid + up * 1.1 * w0, mid, sb, *tail]
            widths = [0.8 * w0, 1.45 * w0, 1.2 * w0] + [w0 * (0.8 - 0.68 * k / 8) for k in range(len(tail))]
            normals = []
            for i in range(len(spine)):
                t = spine[min(i + 1, len(spine) - 1)] - spine[max(i - 1, 0)]
                n = _unit(np.array([-t[1], t[0]]))
                normals.append(n if n is not None else np.array([1.0, 0.0]))
            back = spine[-1] - spine[-2]
            tip_dir = _unit(back) if _unit(back) is not None else -up
            tail_tip = spine[-1] + tip_dir * (0.6 * w0 if tail else 1.2 * w0)
            snout = spine[0] + up * 0.5 * w0
            loop = [snout] + [p + n * w for p, n, w in zip(spine, normals, widths)] + [tail_tip]
            loop += [p - n * w for p, n, w in reversed(list(zip(spine, normals, widths)))]
            painter.setPen(QPen(line, 1.2))
            painter.setBrush(QBrush(_BODY_FILL))
            painter.drawPath(self._closed_curve(loop))

            angle = math.degrees(math.atan2(up[1], up[0])) + 90.0  # rotate ellipses so their long axis follows the body
            self._ellipse(painter, sb + (-up) * 0.35 * w0, 0.35 * w0, 0.85 * w0, angle, QColor("#ececec"), Qt.NoPen)
            for eye in (eye_l, eye_r):
                self._ellipse(painter, eye, 0.6 * w0, 0.8 * w0, angle, QColor("white"), QPen(line, 1.0))
                self._ellipse(painter, eye, 0.35 * w0, 0.55 * w0, angle, QColor("#bdbdbd"), Qt.NoPen)

        painter.setPen(QPen(line, 1.5))
        for a, b in SKELETON:
            p, q = pose[_KP_INDEX[a]], pose[_KP_INDEX[b]]
            if _finite(p, q):
                painter.drawLine(_qp(p), _qp(q))
        painter.setPen(QPen(line.darker(115), 0.8))
        painter.setBrush(QBrush(_BODY_DOT))
        for p in pose:
            if _finite(p):
                painter.drawEllipse(_qp(p), 3.5, 3.5)

    @staticmethod
    def _ellipse(painter, centre, rx, ry, angle, fill, pen) -> None:
        painter.save()
        painter.translate(_qp(centre))
        painter.rotate(angle)
        painter.setPen(pen)
        painter.setBrush(QBrush(fill))
        painter.drawEllipse(QPointF(0, 0), rx, ry)
        painter.restore()

    @staticmethod
    def _closed_curve(points: list[np.ndarray]) -> QPainterPath:
        """A smooth closed curve through the points (Catmull-Rom as cubic Béziers)."""
        path = QPainterPath(_qp(points[0]))
        n = len(points)
        for i in range(n):
            p0, p1, p2, p3 = points[i - 1], points[i], points[(i + 1) % n], points[(i + 2) % n]
            path.cubicTo(_qp(p1 + (p2 - p0) / 6), _qp(p2 - (p3 - p1) / 6), _qp(p2))
        path.closeSubpath()
        return path

    def _paint_range(self, painter: QPainter, view: _View) -> None:
        for item in view.items:
            if item.kind != "range":
                continue
            pts = [p for p in self.to_screen(item.xy) if _finite(p)]
            color = QColor(ROLE_COLORS["component"])
            color.setAlpha(90)
            pen = QPen(color, 14.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            if len(pts) == 1:
                painter.drawPoint(_qp(pts[0]))
            elif pts:
                painter.drawPolyline(QPolygonF([_qp(p) for p in pts]))

    @staticmethod
    def _paint_halo(painter: QPainter, shape: _Shape) -> None:
        pen = QPen(_HALO, 7.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        for a, b in shape.segments:
            painter.drawLine(_qp(a), _qp(b))
        for centre, r, start, sweep in shape.arcs:
            rect = QRectF(centre[0] - r, centre[1] - r, 2 * r, 2 * r)
            path = QPainterPath()
            path.arcMoveTo(rect, start)
            path.arcTo(rect, start, sweep)
            painter.drawPath(path)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(_HALO))
        for centre, radius in shape.dots:
            painter.drawEllipse(_qp(centre), radius + 4.0, radius + 4.0)

    def _paint_reference(self, painter: QPainter, view: _View) -> None:
        xy = self.to_screen(view.items[0].xy)
        if not _finite(xy):
            return
        color = QColor(ROLE_COLORS["reference"])
        d = _unit(xy[1] - xy[0])
        if d is not None:
            reach = 4.0 * (self.width() + self.height()) + float(np.hypot(*self._pan))
            painter.setPen(QPen(color, 1.0, Qt.DashDotLine))
            painter.save()
            painter.setClipRect(self.drawing_rect())  # not through the control bar
            painter.drawLine(_qp(xy[0] - d * reach), _qp(xy[0] + d * reach))
            painter.restore()
        self._arrow(painter, xy[0], xy[1], QPen(color, 2.0), 8.0)
        painter.setPen(QPen(color, 1.4))  # the origin: a small cross on the swim bladder
        for v in (np.array([5.0, 0.0]), np.array([0.0, 5.0])):
            painter.drawLine(_qp(xy[0] - v), _qp(xy[0] + v))

    _LAYERS = ("point", "vector", "projection", "angle", "group")  # paint order within a role: arcs on top

    def _paint_items(self, painter: QPainter, view: _View) -> None:
        pose = self.to_screen(view.pose)
        for role in ("reference", "component", "value"):
            color = QColor(ROLE_COLORS[role])
            pen = QPen(color, _WIDTH[role])
            for kind in self._LAYERS:
                for item, shown in zip(view.items[1:], view.display[1:]):
                    if item.kind != kind or item.role != role:
                        continue
                    xy = self.to_screen(item.xy)
                    if kind == "group":
                        self._paint_group(painter, view, xy, pen)
                    elif not _finite(xy):
                        continue
                    elif kind == "vector":
                        self._arrow(painter, xy[0], xy[1], pen, 9.0 if role == "value" else 7.0)
                    elif kind == "point":
                        if shown in KEYPOINT_NAMES:  # a ring around the keypoint's own dot
                            if role == "reference":
                                continue
                            painter.setPen(QPen(color, max(_WIDTH[role], 1.6)))
                            painter.setBrush(Qt.NoBrush)
                            painter.drawEllipse(_qp(xy[0]), 6.5, 6.5)
                        else:
                            painter.setPen(QPen(color, 1.0))
                            painter.setBrush(QBrush(color))
                            painter.drawEllipse(_qp(xy[0]), 3.5, 3.5)
                    elif kind == "angle":
                        self._paint_angle(painter, xy, pen)
                    elif kind == "projection":
                        self._paint_projection(painter, xy, pen)

    def _group_bracket(self, view: _View, xy: np.ndarray) -> list[np.ndarray]:
        side = self.to_screen(view.group_side) if view.group_side is not None else np.full(2, np.nan)
        return _bracket(xy, side)

    def _paint_group(self, painter: QPainter, view: _View, xy: np.ndarray, pen: QPen) -> None:
        bracket = self._group_bracket(view, xy)
        strong = QPen(pen.color(), 3.0, Qt.SolidLine, Qt.FlatCap, Qt.RoundJoin)
        painter.setPen(strong)
        painter.setBrush(Qt.NoBrush)
        if bracket:
            painter.drawPolyline(QPolygonF([_qp(p) for p in bracket]))
        elif len(xy) and _finite(xy[0]):
            painter.drawEllipse(_qp(xy[0]), 10.0, 10.0)

    def _paint_ghosts(self, painter: QPainter, scene: _Scene) -> None:
        if self._hover_entry is None:
            return
        for shape in scene.shapes:
            if shape.ghost and shape.key == self._hover_entry:
                for centre, radius in shape.dots:
                    painter.setPen(QPen(_HALO.darker(150), 2.0))
                    painter.setBrush(Qt.NoBrush)
                    painter.drawEllipse(_qp(centre), radius, radius)

    def _arrow(self, painter: QPainter, start: np.ndarray, end: np.ndarray, pen: QPen, size: float = 9.0) -> None:
        painter.setPen(pen)
        painter.drawLine(_qp(start), _qp(end))
        d = _unit(end - start)
        if d is not None:
            self._head(painter, end, d, pen.color(), size)

    @staticmethod
    def _head(painter: QPainter, tip: np.ndarray, d: np.ndarray, color: QColor, size: float = 9.0) -> None:
        n = np.array([-d[1], d[0]])
        base = tip - d * size
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(color))
        painter.drawPolygon(QPolygonF([_qp(tip), _qp(base + n * size * 0.4), _qp(base - n * size * 0.4)]))

    def _paint_angle(self, painter: QPainter, xy: np.ndarray, pen: QPen) -> None:
        arc = _arc(xy)
        if arc is None:
            return
        vertex, r, start, sweep = arc
        rect = QRectF(vertex[0] - r, vertex[1] - r, 2 * r, 2 * r)
        path = QPainterPath()
        path.arcMoveTo(rect, start)
        path.arcTo(rect, start, sweep)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(path)
        if sweep != 0:
            end = math.radians(start + sweep)
            tip = vertex + r * np.array([math.cos(end), -math.sin(end)])
            tangent = np.array([-math.sin(end), -math.cos(end)]) * (1 if sweep > 0 else -1)
            self._head(painter, tip, tangent, pen.color(), 4.0 + 2.0 * pen.widthF())

    def _paint_projection(self, painter: QPainter, xy: np.ndarray, pen: QPen) -> None:
        point, foot = xy[0], xy[1]
        dashed = QPen(pen)
        dashed.setStyle(Qt.DashLine)
        painter.setPen(dashed)
        painter.drawLine(_qp(point), _qp(foot))
        up = _unit(point - foot)
        length = float(np.hypot(*(point - foot)))
        if up is not None and length > 4:
            a = min(9.0, 0.4 * length)
            along = np.array([-up[1], up[0]])
            painter.setPen(QPen(pen.color(), 1.2))
            painter.setBrush(Qt.NoBrush)
            painter.drawPolyline(QPolygonF([_qp(foot + a * along), _qp(foot + a * along + a * up), _qp(foot + a * up)]))
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(pen.color()))
        painter.drawEllipse(_qp(foot), 2.5, 2.5)

    def _paint_labels(self, painter: QPainter, scene: _Scene) -> None:
        font, bold = self._small_font(), QFont(self.font())
        bold.setBold(True)
        for label in scene.labels:
            rect = label.rect
            if label.leader:
                x = min(max(float(label.anchor[0]), rect.left()), rect.right())
                y = min(max(float(label.anchor[1]), rect.top()), rect.bottom())
                painter.setPen(QPen(label.color, 0.8))
                painter.drawLine(_qp(label.anchor), QPointF(x, y))
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(QColor(255, 255, 255, 200 if label.boxed else 150)))
            painter.drawRoundedRect(rect, 3, 3)
            painter.setFont(bold if label.boxed else font)
            painter.setPen(label.color)
            painter.drawText(rect, Qt.AlignCenter, label.text)

    def _paint_key(self, painter: QPainter, scene: _Scene) -> None:
        if scene.key_box is None:
            return
        font = self._small_font()
        bold = QFont(font)
        bold.setBold(True)
        painter.setPen(QPen(QColor("#d0d0d0"), 1.0))
        painter.setBrush(QBrush(QColor(255, 255, 255, 215)))
        painter.drawRoundedRect(scene.key_box, 4, 4)
        painter.setFont(bold)
        painter.setPen(QColor("#333333"))
        heading = QRectF(scene.key_box.left() + 6, scene.key_box.top() + 2, scene.key_box.width() - 12, 16)
        painter.drawText(heading, Qt.AlignLeft | Qt.AlignVCenter, "Key ▸" if self._key_collapsed else "Key ▾")
        sym_w = max(QFontMetricsF(bold).horizontalAdvance(s) for s, _ in KEY_ENTRIES) + 12
        for symbol, text, rect in scene.key_rows:
            if symbol == self._hover_key:
                painter.setPen(Qt.NoPen)
                painter.setBrush(QBrush(_HALO))
                painter.drawRoundedRect(rect, 3, 3)
            painter.setFont(bold)
            painter.setPen(QColor(ROLE_COLORS["reference"]))
            painter.drawText(QRectF(rect.left() + 2, rect.top(), sym_w, rect.height()), Qt.AlignLeft | Qt.AlignTop,
                             symbol)  # fmt: skip
            painter.setFont(font)
            painter.setPen(QColor("#444444"))
            painter.drawText(QRectF(rect.left() + 2 + sym_w, rect.top(), rect.width() - sym_w - 2, rect.height()),
                             Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap, text)  # fmt: skip
