"""The fish sketch with live highlighting (spec #16, ticket #22).

A stylised fish (outline, skeleton, the 12 keypoints in the lab's keypoint colours) in the built-in bent example pose
or in the real pose of one ticked file at the trace cursor, turned into the body frame (swim bladder at the widget
centre, v_ref pointing up). On top, the selected variable's highlight geometry from ``evaluate(...,
geometry_frames=(frame,))`` plus the reference axis, which is always drawn. Everything drawn is also exposed as data
(``drawn_items``, ``pose_xy``, ``value_text``) for tests.

Work is lazy: setters only mark the view stale and schedule a repaint; the evaluation runs once when the view is next
painted or queried, so a burst of cursor moves costs one evaluation per repaint. Evaluation is kept cheap on the GUI
thread: only the rows the shown column and the reference axis need are evaluated, with geometry for a block of
``GEOMETRY_BLOCK`` frames around the cursor, and the result is cached, so a cursor move inside the block evaluates
nothing.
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
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSpinBox, QVBoxLayout, QWidget

from fintrack.core import KEYPOINT_COLORS, KEYPOINTS, SKELETON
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

EXAMPLE_LABEL = "Example pose"
DEFAULT_MEMBER = 6  # spec story 58: families default to tail6
_EXAMPLE_FPS = 100.0  # any positive rate: the example pose is one frame, so no value depends on it
_SB = KEYPOINT_NAMES.index("p_sb")
_EYE_L = KEYPOINT_NAMES.index("p_eyeL")
_EYE_R = KEYPOINT_NAMES.index("p_eyeR")
_TAIL = [KEYPOINT_NAMES.index(f"p_t{k}") for k in range(1, 10)]
_KEYPOINT_COLOR = {kp: QColor(*KEYPOINT_COLORS[name]) for kp, name in zip(KEYPOINT_NAMES, KEYPOINTS)}
_KP_INDEX = {name: i for i, name in enumerate(KEYPOINTS)}

GEOMETRY_BLOCK = 256  # track rows per cached geometry block
_CACHE_SIZE = 8  # cached evaluations (sub-set, file, fps, window, block)
_MARGIN = 36.0  # px kept free around the fish (the top strip holds the controls)
_HIGHLIGHT = QColor("#d84315")
_AXIS = QColor("#1565c0")
_BODY_FILL = QColor("#f4f4f4")
_BODY_LINE = QColor("#7a7a7a")


@dataclass(frozen=True)
class DrawnItem:
    kind: str  # "point" | "vector" | "angle" | "projection" | "axis"
    xy: np.ndarray  # (k, 2) original pose-pixel coordinates at the shown frame
    label: str
    sign: int = 0  # angle items: +1 / -1 / 0; 0 for every other kind
    dashed: bool = False  # True for projection items
    right_angle_mark: bool = False  # True for projection items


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
    display_labels: dict[str, str] = field(default_factory=dict)
    message: str = ""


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


class FishSketch(QWidget):
    """The middle region of the Kinematics tab."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumSize(220, 220)
        self.setAutoFillBackground(False)

        self.pose_box = QComboBox()
        self.pose_box.addItem(EXAMPLE_LABEL)
        self.pose_box.setToolTip("Pose shown: the built-in example, or a ticked file at the trace cursor")
        self.member_spin = QSpinBox()
        self.member_spin.setRange(DEFAULT_MEMBER, DEFAULT_MEMBER)
        self.member_spin.setValue(DEFAULT_MEMBER)
        self.member_spin.setEnabled(False)
        self.member_spin.setToolTip("Family member shown")

        top = QHBoxLayout()
        top.setContentsMargins(4, 4, 4, 0)
        top.addWidget(self.pose_box, 1)
        top.addStretch(0)
        top.addWidget(QLabel("Member"))
        top.addWidget(self.member_spin)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addStretch(1)

        self._variable_set = VariableSet.default()
        self._compiled: CompiledSet = compile_variable_set(self._variable_set)
        self._selected: str | None = None
        self._entries: list[PoseFileEntry] = []  # ticked, with a frame rate: pose_box item i + 1
        self._cursor: int | None = None
        self._tracks: dict[Path, tuple[tuple, object]] = {}  # path -> (key, PoseTrack), like PreviewEvaluator
        self._evaluations: dict[tuple, object] = {}  # (sub-set, track key, fps, window, block) -> Evaluation
        self._view: _View | None = None

        self.pose_box.currentIndexChanged.connect(self._stale)
        self.member_spin.valueChanged.connect(self._stale)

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
        scale = self._scale(view)
        centre = np.array([self.width() / 2.0, self.height() / 2.0])
        return centre + scale * ((xy - view.origin) @ view.rotation.T)

    def value_text(self) -> str:
        return self._current().value_text

    # --- state -----------------------------------------------------------------------------------------------------

    def _stale(self, *_args) -> None:
        self._view = None
        self.update()

    def _current(self) -> _View:
        if self._view is None:
            self._view = self._compute()
        return self._view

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
        items = [DrawnItem("axis", axis_xy, "v_ref")]
        seen = {("axis", "v_ref")}
        value_text = ""
        if ev is not None and column is not None:
            for g in ev.geometry.get(column, ()):
                if (g.kind, g.label) in seen:
                    continue
                seen.add((g.kind, g.label))
                xy = np.array(g.xy[gi], dtype=float)
                if g.kind == "angle":
                    items.append(DrawnItem("angle", xy, g.label, sign=_angle_sign(xy)))
                elif g.kind == "projection":
                    items.append(DrawnItem("projection", xy, g.label, dashed=True, right_angle_mark=True))
                else:
                    items.append(DrawnItem(g.kind, xy, g.label))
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
            display_labels=self._display_labels(column, items),
            message=message,
        )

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

    def _display_labels(self, column: str | None, items: list[DrawnItem]) -> dict[str, str]:
        """Family members: inner labels keep the raw index text ("p_t[i] - p_sb"); show the member instead."""
        check = self._check(self._selected)
        row = self._compiled.rows.get(check.name) if check is not None and check.members else None
        var = row.parsed.family_var if row is not None else None
        if not var or column is None:
            return {}
        pattern = re.compile(r"\[\s*" + re.escape(var) + r"\s*\]")
        member = str(self.member_spin.value())
        return {i.label: pattern.sub(member, i.label) for i in items}

    def _scale(self, view: _View) -> float:
        half = min(self.width(), self.height()) / 2.0 - _MARGIN
        return max(half, 10.0) / view.extent

    # --- painting --------------------------------------------------------------------------------------------------

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.fillRect(self.rect(), QColor("white"))
            view = self._current()
            pose = self.to_screen(view.pose)
            self._paint_fish(painter, pose)
            self._paint_items(painter, view)
            self._paint_text(painter, view)
        except Exception:  # painting must never raise into Qt  # noqa: BLE001
            pass
        finally:
            painter.end()

    def _paint_fish(self, painter: QPainter, pose: np.ndarray) -> None:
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
            painter.setPen(QPen(_BODY_LINE, 1.2))
            painter.setBrush(QBrush(_BODY_FILL))
            painter.drawPath(self._closed_curve(loop))

            angle = math.degrees(math.atan2(up[1], up[0])) + 90.0  # rotate ellipses so their long axis follows the body
            self._ellipse(painter, sb + (-up) * 0.35 * w0, 0.35 * w0, 0.85 * w0, angle, QColor("#cfcfcf"), Qt.NoPen)
            for eye in (eye_l, eye_r):
                self._ellipse(painter, eye, 0.6 * w0, 0.8 * w0, angle, QColor("white"), QPen(_BODY_LINE, 1.0))
                self._ellipse(painter, eye, 0.35 * w0, 0.55 * w0, angle, QColor("#5a5a5a"), Qt.NoPen)

        for a, b in SKELETON:
            p, q = pose[_KP_INDEX[a]], pose[_KP_INDEX[b]]
            if _finite(p, q):
                painter.setPen(QPen(QColor(*KEYPOINT_COLORS[b]).darker(115), 1.5))
                painter.drawLine(_qp(p), _qp(q))
        for kp, p in zip(KEYPOINT_NAMES, pose):
            if _finite(p):
                painter.setPen(QPen(QColor("#333333"), 0.8))
                painter.setBrush(QBrush(_KEYPOINT_COLOR[kp]))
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

    _LAYERS = ("axis", "point", "vector", "projection", "angle")  # paint order: arcs on top, axis underneath

    def _paint_items(self, painter: QPainter, view: _View) -> None:
        for kind in self._LAYERS:
            for item in view.items:
                if item.kind != kind:
                    continue
                xy = self.to_screen(item.xy)
                top = item.label == view.column
                color = _AXIS if kind == "axis" else _HIGHLIGHT
                pen = QPen(color, 2.6 if top else 1.8)
                label = view.display_labels.get(item.label, item.label)
                if kind == "axis":
                    self._paint_axis(painter, xy, label)
                elif not _finite(xy):
                    continue
                elif kind == "vector":
                    self._arrow(painter, xy[0], xy[1], pen)
                    self._label(painter, (xy[0] + xy[1]) / 2, label, color)
                elif kind == "point":
                    painter.setPen(QPen(color, 2.0))
                    if item.label in _KEYPOINT_COLOR:  # a ring around the keypoint's own dot; its name is evident
                        painter.setBrush(Qt.NoBrush)
                        painter.drawEllipse(_qp(xy[0]), 6.5, 6.5)
                    else:
                        painter.setBrush(QBrush(color))
                        painter.drawEllipse(_qp(xy[0]), 4.0, 4.0)
                        self._label(painter, xy[0], label, color)
                elif kind == "angle":
                    self._paint_angle(painter, xy, pen)
                elif kind == "projection":
                    self._paint_projection(painter, xy, pen)

    def _paint_axis(self, painter: QPainter, xy: np.ndarray, label: str) -> None:
        if not _finite(xy):
            return
        d = _unit(xy[1] - xy[0])
        if d is not None:
            reach = float(np.hypot(self.width(), self.height()))
            pen = QPen(_AXIS, 1.0, Qt.DashDotLine)
            painter.setPen(pen)
            painter.drawLine(_qp(xy[0] - d * reach), _qp(xy[0] + d * reach))
        self._arrow(painter, xy[0], xy[1], QPen(_AXIS, 2.2))
        self._label(painter, xy[1], label, _AXIS)

    def _arrow(self, painter: QPainter, start: np.ndarray, end: np.ndarray, pen: QPen) -> None:
        painter.setPen(pen)
        painter.drawLine(_qp(start), _qp(end))
        d = _unit(end - start)
        if d is not None:
            self._head(painter, end, d, pen.color())

    @staticmethod
    def _head(painter: QPainter, tip: np.ndarray, d: np.ndarray, color: QColor, size: float = 9.0) -> None:
        n = np.array([-d[1], d[0]])
        base = tip - d * size
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(color))
        painter.drawPolygon(QPolygonF([_qp(tip), _qp(base + n * size * 0.4), _qp(base - n * size * 0.4)]))

    def _paint_angle(self, painter: QPainter, xy: np.ndarray, pen: QPen) -> None:
        vertex, u, v = xy[0], xy[1] - xy[0], xy[2] - xy[0]
        lu, lv = float(np.hypot(*u)), float(np.hypot(*v))
        if lu == 0 or lv == 0:
            return
        sweep = _signed_angle(u, v)  # screen and image share the y-down convention; the body frame is a rotation
        start = math.degrees(math.atan2(-u[1], u[0]))
        r = min(max(0.6 * min(lu, lv), 18.0), 60.0)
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
            self._head(painter, tip, tangent, pen.color(), 8.0)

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

    def _label(self, painter: QPainter, at: np.ndarray, text: str, color: QColor) -> None:
        if not text or not _finite(at):
            return
        font = QFont(self.font())
        font.setPointSizeF(max(font.pointSizeF() - 1, 7))
        painter.setFont(font)
        painter.setPen(color.darker(120))
        painter.drawText(_qp(at + np.array([7.0, -5.0])), text)

    def _paint_text(self, painter: QPainter, view: _View) -> None:
        font = QFont(self.font())
        font.setBold(True)
        painter.setFont(font)
        metrics = QFontMetricsF(font)
        text = view.value_text
        if text:
            anchor = None
            for item in view.items:
                if item.label == view.column and _finite(item.xy):
                    anchor = self.to_screen(item.xy).mean(axis=0) + np.array([14.0, 18.0])
                    break
            if anchor is None:
                anchor = np.array([8.0, self.height() - 12.0])
            w, h = metrics.horizontalAdvance(text) + 8, metrics.height() + 4
            x = min(max(float(anchor[0]), 4.0), self.width() - w - 4)
            y = min(max(float(anchor[1]), _MARGIN + h), self.height() - 4)
            box = QRectF(x, y - h, w, h)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(QColor(255, 255, 255, 180)))
            painter.drawRoundedRect(box, 3, 3)
            painter.setPen(_HIGHLIGHT.darker(130))
            painter.drawText(box, Qt.AlignCenter, text)
        if view.message:
            painter.setPen(QColor("#b00020"))
            painter.drawText(QRectF(8, self.height() - 40, self.width() - 16, 36), Qt.TextWordWrap, view.message)
