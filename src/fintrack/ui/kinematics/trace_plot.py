"""The trace plot of the Kinematics tab (spec #16): one curve per ticked pose file and column."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QComboBox, QLabel, QVBoxLayout, QWidget

from fintrack.core.kinematics import PoseFileEntry
from fintrack.core.kinematics.types import Evaluation, ValueType

# One fixed palette (the matplotlib "tab10" colours), at least 9 distinct colours.
_PALETTE = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
)
_STYLES = (("solid", Qt.PenStyle.SolidLine), ("dash", Qt.PenStyle.DashLine), ("dot", Qt.PenStyle.DotLine))
_FAMILY_RE = re.compile(r"_(\d+)$")


@dataclass
class _Curve:
    label: str
    frames: np.ndarray
    y: np.ndarray
    fps: float
    color: str
    style: str
    item: pg.PlotDataItem


def _unwrap(a: np.ndarray) -> np.ndarray:
    """Unwrap degrees over the finite values in order; NaN stay NaN. (Local copy: evaluate._unwrap is private.)"""
    out = np.array(a, dtype=float)
    ok = np.isfinite(out)
    if ok.sum() > 1:
        out[ok] = np.unwrap(out[ok], period=360.0)
    return out


def _file_labels(items: Sequence[tuple[PoseFileEntry, Evaluation]]) -> list[str]:
    seen: dict[str, int] = {}
    labels = []
    for entry, _ in items:
        base = entry.video_id or Path(entry.path).stem
        seen[base] = seen.get(base, 0) + 1
        labels.append(base if seen[base] == 1 else f"{base} ({seen[base]})")
    return labels


def _columns(name: str, names) -> list[str]:
    """`name` itself, then the family members `name_i` ascending."""
    members = []
    for col in names:
        m = _FAMILY_RE.search(col)
        if m and col[: m.start()] == name:
            members.append((int(m.group(1)), col))
    return ([name] if name in names else []) + [c for _, c in sorted(members)]


class TracePlot(QWidget):
    cursorMoved = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.plot_widget = pg.PlotWidget()
        self.plot_widget.addLegend()
        self.cursor_line = pg.InfiniteLine(movable=True)
        self.plot_widget.addItem(self.cursor_line)
        self.unit_box = QComboBox()
        self.unit_box.addItems(["Frames", "ms"])
        self._info = QLabel()
        self._info.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(self.unit_box)
        layout.addWidget(self.plot_widget)
        layout.addWidget(self._info)

        self._unit = "frames"
        self._items: list[tuple[PoseFileEntry, Evaluation]] = []
        self._name: str | None = None
        self._curves: list[_Curve] = []
        self._regions: list[tuple[str, pg.LinearRegionItem]] = []
        self._summary = ""
        self._message = ""
        self._cursor_frame: int | None = None
        self._moving_line = False
        self.cursor_line.sigPositionChanged.connect(self._on_line_moved)
        self.unit_box.currentIndexChanged.connect(self._on_unit_box)
        self._redraw()

    # ---- public API ----
    def show_variable(self, items: Sequence[tuple[PoseFileEntry, Evaluation]], name: str | None) -> None:
        self._items = list(items)
        self._name = name
        self._redraw()
        if self._curves:
            frames = self._items[0][1].frames
            if self._cursor_frame is None or self._cursor_frame not in frames:
                self.set_cursor_frame(int(frames[0]) if len(frames) else 0)
            else:
                self._place_line()

    def set_x_unit(self, unit: str) -> None:
        if unit not in ("frames", "ms"):
            raise ValueError(f"unknown x unit {unit!r}; expected 'frames' or 'ms'")
        self._unit = unit
        self.unit_box.blockSignals(True)
        self.unit_box.setCurrentIndex(0 if unit == "frames" else 1)
        self.unit_box.blockSignals(False)
        self._redraw()
        self._place_line()

    def x_unit(self) -> str:
        return self._unit

    def curve_labels(self) -> list[str]:
        return [c.label for c in self._curves]

    def _curve(self, label: str) -> _Curve:
        for c in self._curves:
            if c.label == label:
                return c
        raise KeyError(label)

    def curve_data(self, label: str) -> tuple[np.ndarray, np.ndarray]:
        c = self._curve(label)
        return self._x(c.frames, c.fps), c.y

    def curve_color(self, label: str) -> str:
        return self._curve(label).color

    def curve_style(self, label: str) -> str:
        return self._curve(label).style

    def window_regions(self) -> list[tuple[str, float, float]]:
        return [(label, *map(float, region.getRegion())) for label, region in self._regions]

    def summary_text(self) -> str:
        return self._summary

    def message_text(self) -> str:
        return self._message

    def set_cursor_frame(self, frame: int) -> None:
        changed = frame != self._cursor_frame
        self._cursor_frame = int(frame)
        self._place_line()
        if changed:
            self.cursorMoved.emit(int(frame))

    def cursor_frame(self) -> int | None:
        return self._cursor_frame

    # ---- internals ----
    def _first_fps(self) -> float:
        fps = self._items[0][0].fps if self._items else None
        return float(fps) if fps else 1000.0  # no fps: 1 frame = 1 ms

    def _x(self, frames: np.ndarray, fps: float) -> np.ndarray:
        frames = np.asarray(frames, dtype=float)
        return frames if self._unit == "frames" else frames * 1000 / fps

    def _place_line(self) -> None:
        if self._cursor_frame is None:
            return
        x = float(self._x(np.array([self._cursor_frame]), self._first_fps())[0])
        self._moving_line = True
        try:
            self.cursor_line.setValue(x)
        finally:
            self._moving_line = False

    def _on_line_moved(self, *_args) -> None:
        if self._moving_line or not self._items:
            return
        x = float(self.cursor_line.value())
        frame = round(x) if self._unit == "frames" else round(x * self._first_fps() / 1000)
        if frame != self._cursor_frame:
            self._cursor_frame = frame
            self.cursorMoved.emit(frame)

    def _on_unit_box(self, index: int) -> None:
        self.set_x_unit("frames" if index == 0 else "ms")

    def _clear(self) -> None:
        for c in self._curves:
            self.plot_widget.removeItem(c.item)
        for _, region in self._regions:
            self.plot_widget.removeItem(region)
        self._curves, self._regions = [], []
        self._summary = self._message = ""

    def _redraw(self) -> None:
        self._clear()
        self.plot_widget.getAxis("bottom").setLabel("Frame" if self._unit == "frames" else "Time (ms)")
        self._fill()
        self._info.setText(self._message or self._summary)

    def _fill(self) -> None:
        name, items = self._name, self._items
        if name is None:
            self._message = "Select a variable in the table to plot it."
            return
        if not items:
            self._message = "Tick a pose file to plot it."
            return
        columns = _columns(name, {c for _, ev in items for c in ev.value_types})
        if not columns:
            self._message = f"Fix the errors in {name} to plot it."
            return
        vtype = next(ev.value_types[columns[0]] for _, ev in items if columns[0] in ev.value_types)
        if vtype in (ValueType.POINT, ValueType.VECTOR):
            self._message = f"{name} is a {vtype.value}; only numbers, angles and summaries can be plotted."
            return
        labels = _file_labels(items)
        if vtype is ValueType.SUMMARY:
            self._fill_summary(columns, labels)
        else:
            self._fill_curves(columns, labels, family=len(columns) > 1 or columns[0] != name)

    def _fill_summary(self, columns: list[str], labels: list[str]) -> None:
        lines = []
        for label, (_, ev) in zip(labels, self._items):
            for col in columns:
                if col not in ev.summaries:
                    continue
                value = ev.summaries[col]
                if not np.isfinite(value):
                    lines.append(f"{label}: {col} = no data")
                    continue
                unit = ev.units.get(col, "")
                lines.append(f"{label}: {col} = {value:.4g}" + (f" {unit}" if unit not in ("", "1") else ""))
        self._summary = "\n".join(lines)

    def _fill_curves(self, columns: list[str], labels: list[str], family: bool) -> None:
        for fi, (label, (entry, ev)) in enumerate(zip(labels, self._items)):
            fps = float(entry.fps) if entry.fps else 1000.0
            for ci, col in enumerate(columns):
                if col not in ev.traces:
                    continue
                y = np.asarray(ev.traces[col], dtype=float)
                if ev.value_types.get(col) is ValueType.ANGLE:
                    y = _unwrap(y)
                color = _PALETTE[(ci if family else fi) % len(_PALETTE)]
                style, qstyle = _STYLES[(fi if family else 0) % len(_STYLES)]
                curve_label = f"{label}: {col}"
                item = pg.PlotDataItem(
                    self._x(ev.frames, fps),
                    y,
                    pen=pg.mkPen(color, width=1.5, style=qstyle),
                    name=curve_label,
                    connect="finite",
                )
                self.plot_widget.addItem(item)
                # After addItem: before it the item has no ViewBox and pyqtgraph's clip/downsample path fails.
                item.setDownsampling(auto=True, method="peak")
                item.setClipToView(True)
                self._curves.append(_Curve(curve_label, np.asarray(ev.frames), y, fps, color, style, item))
            if entry.window is not None:
                lo, hi = (float(v) for v in self._x(np.array(entry.window), fps))
                region = pg.LinearRegionItem(values=(lo, hi), movable=False, brush=pg.mkBrush(128, 128, 128, 40))
                self.plot_widget.addItem(region)
                self._regions.append((label, region))
