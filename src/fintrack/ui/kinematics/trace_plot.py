"""The trace plot of the Kinematics tab (spec #16): one curve per ticked pose file and column."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QMarginsF, QRectF, QSize, QSizeF, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPageLayout, QPageSize, QPainter, QPdfWriter, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from fintrack.ui.kinematics.flow_layout import AutoLabel, FlowLayout
from fintrack.core.kinematics import PoseFileEntry
from fintrack.core.kinematics.types import Evaluation, ValueType

# "distinct": the matplotlib "tab10" colours (a gradient is wrong for unordered things).
_DISTINCT = (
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
PALETTES = ("viridis", "plasma", "cividis", "coolwarm", "distinct")
BACKGROUNDS = {"White": ("#ffffff", "#000000"), "Black": ("#000000", "#ffffff")}  # name -> (background, foreground)
_COOLWARM = ((59, 76, 192), (221, 221, 221), (180, 4, 38))  # Moreland's cool-warm endpoints and midpoint
_STYLES = (("solid", Qt.PenStyle.SolidLine), ("dash", Qt.PenStyle.DashLine), ("dot", Qt.PenStyle.DotLine))
_FAMILY_RE = re.compile(r"_(\d+)$")


def _together(*widgets: QWidget) -> QWidget:
    """Widgets that stay on one line together (a caption and its control)."""
    box = QWidget()
    lay = QHBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    for w in widgets:
        lay.addWidget(w)
    return box


@dataclass
class _Curve:
    label: str
    frames: np.ndarray
    y: np.ndarray
    fps: float
    color: str
    style: str
    item: pg.PlotDataItem


def _gradient(palette: str, n: int, dark_background: bool) -> list[str]:
    """`n` colours (hex) along `palette`, kept away from the end that vanishes into the background."""
    if palette == "distinct":
        return [_DISTINCT[i % len(_DISTINCT)] for i in range(n)]
    lo, hi = (0.15, 1.0) if dark_background else (0.0, 0.85)
    pos = np.linspace(lo, hi, n) if n > 1 else np.array([(lo + hi) / 2])
    if palette == "coolwarm":
        stops = np.array(_COOLWARM, dtype=float)
        out = []
        for t in pos:
            x = t * (len(stops) - 1)
            i = min(int(x), len(stops) - 2)
            r, g, b = (stops[i] + (x - i) * (stops[i + 1] - stops[i])).round().astype(int)
            out.append(QColor(int(r), int(g), int(b)).name())
        return out
    cmap = pg.colormap.get(palette)
    return [QColor(cmap.map(float(t), mode="qcolor")).name() for t in pos]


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
        self.plot_widget = pg.PlotWidget(background=BACKGROUNDS["White"][0])
        self.plot_widget.setMinimumSize(160, 120)  # small: the plot scales down with its region
        self.cursor_line = pg.InfiniteLine(movable=True)
        self.plot_widget.addItem(self.cursor_line)
        self.unit_box = QComboBox()
        self.unit_box.addItems(["Frames", "ms"])
        self.palette_box = QComboBox()
        self.palette_box.addItems(list(PALETTES))
        self.background_box = QComboBox()
        self.background_box.addItems(list(BACKGROUNDS))
        self.save_button = QPushButton("Save plot…")
        # Replaceable (tests): suggested file name -> chosen path, or None when cancelled.
        self.choose_plot_file: Callable[[str], str | None] = self._ask_plot_file
        self.legend_list = QListWidget()  # scrolls by itself when long
        self.legend_list.setIconSize(QSize(32, 10))
        self.legend_panel = QWidget()
        legend_layout = QVBoxLayout(self.legend_panel)
        legend_layout.setContentsMargins(0, 0, 0, 0)
        legend_layout.addWidget(self.legend_list)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.addWidget(self.plot_widget)
        self.splitter.addWidget(self.legend_panel)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 0)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setSizes([800, 150])
        self.legend_button = QToolButton()
        self.legend_button.setText("Legend ▾")
        self.legend_button.setCheckable(True)
        self.legend_button.setChecked(True)
        self.legend_button.setToolTip("Show or hide the legend")
        self.legend_button.toggled.connect(self._update_legend_visibility)
        self._info = AutoLabel()
        self.save_label = AutoLabel()  # where the plot was saved, or why it could not be
        # Replaceable (tests): (text, ok) -> shown to the user.
        self.show_save_message: Callable[[str, bool], None] = self._show_save_message
        bar = FlowLayout()
        for caption, box in (
            ("X axis:", self.unit_box),
            ("Palette:", self.palette_box),
            ("Background:", self.background_box),
        ):
            label = QLabel(caption)
            label.setBuddy(box)
            bar.addWidget(_together(label, box))
        bar.addWidget(self.save_button)
        bar.addWidget(self.legend_button)
        self.toolbar = bar
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)
        layout.addLayout(bar)
        layout.addWidget(self.splitter, 1)
        layout.addWidget(self.save_label)
        layout.addWidget(self._info)

        item = self.plot_widget.getPlotItem()
        item.layout.setContentsMargins(2, 2, 4, 2)  # the plot takes nearly all of its region
        item.setTitle(None)
        self._palette = "viridis"
        self._background = "White"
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
        self.palette_box.currentTextChanged.connect(self._on_palette_box)
        self.background_box.currentTextChanged.connect(self._on_background_box)
        self.save_button.clicked.connect(lambda *_: self.save_plot())
        self._apply_background()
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

    def palette_names(self) -> list[str]:
        return list(PALETTES)

    def palette(self) -> str:
        return self._palette

    def set_palette(self, name: str) -> None:
        if name not in PALETTES:
            raise ValueError(f"unknown palette {name!r}; expected one of {', '.join(PALETTES)}")
        self._palette = name
        self.palette_box.blockSignals(True)
        self.palette_box.setCurrentText(name)
        self.palette_box.blockSignals(False)
        self._redraw()
        self._place_line()

    def background(self) -> str:
        return self._background

    def set_background(self, name: str) -> None:
        if name not in BACKGROUNDS:
            raise ValueError(f"unknown background {name!r}; expected one of {', '.join(BACKGROUNDS)}")
        self._background = name
        self.background_box.blockSignals(True)
        self.background_box.setCurrentText(name)
        self.background_box.blockSignals(False)
        self._apply_background()
        self._redraw()  # curve colours depend on the background
        self._place_line()

    def foreground_color(self) -> str:
        """Colour of axes, text and the cursor line on the current background."""
        return BACKGROUNDS[self._background][1]

    def legend_entries(self) -> list[str]:
        return [self.legend_list.item(i).text() for i in range(self.legend_list.count())]

    def save_plot(self) -> str | None:
        """Ask for a file (`choose_plot_file`) and write the plot as PNG, SVG or PDF by its extension (default PNG).

        Returns the written path, or None when the chooser was cancelled."""
        chosen = self.choose_plot_file("kinematics_plot.png")
        if not chosen:
            return None
        path = Path(chosen)
        ext = path.suffix.lower()
        if ext not in (".png", ".svg", ".pdf"):
            path = path.with_name(path.name + ".png")
            ext = ".png"
        try:
            self._write_plot(path, ext)
        except Exception as e:  # noqa: BLE001  # nothing may escape the Qt slot
            self.show_save_message(f"Couldn't save the plot to {path}: {e}", False)
            return None
        self.show_save_message(f"Saved the plot to {path}", True)
        return str(path)

    def _show_save_message(self, text: str, ok: bool) -> None:
        self.save_label.setStyleSheet("" if ok else "color: #c81e1e;")
        self.save_label.setText(text)

    def _write_plot(self, path: Path, ext: str) -> None:
        item = self.plot_widget.getPlotItem()
        # A legend only for the export (same labels/colours/styles as the side legend); the screen is unchanged.
        legend = pg.LegendItem(offset=(-10, 10), labelTextColor=self.foreground_color())
        legend.setParentItem(item.vb)
        for c in self._curves:
            legend.addItem(c.item, c.label)
        try:
            self._export(item, path, ext)
        finally:
            for c in self._curves:
                legend.removeItem(c.item)
            try:  # the anchor connected itself to the view box; undo that
                item.vb.geometryChanged.disconnect(legend._GraphicsWidgetAnchor__geometryChanged)
            except Exception:  # noqa: BLE001
                pass
            if legend.scene() is not None:  # (setParentItem(None) would try to re-anchor and raise)
                legend.scene().removeItem(legend)

    def _export(self, item, path: Path, ext: str) -> None:
        if ext == ".png":
            from pyqtgraph.exporters import ImageExporter

            exporter = ImageExporter(item)
            exporter.parameters()["width"] = max(1200, int(exporter.parameters()["width"]))
            exporter.export(str(path))
            if not path.is_file() or path.stat().st_size == 0:  # QImage.save's failure is not reported by pyqtgraph
                path.unlink(missing_ok=True)
                raise OSError("the file could not be written")
        else:
            from pyqtgraph.exporters import SVGExporter

            svg_path = path if ext == ".svg" else path.with_name(path.name + ".tmp.svg")
            SVGExporter(item).export(str(svg_path))
            if ext == ".pdf":
                try:
                    self._svg_to_pdf(svg_path, path)
                    if not path.is_file() or path.stat().st_size == 0:
                        path.unlink(missing_ok=True)
                        raise OSError("the file could not be written")
                finally:
                    svg_path.unlink(missing_ok=True)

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

    def _ask_plot_file(self, suggested: str) -> str | None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save plot", suggested, "PNG image (*.png);;SVG image (*.svg);;PDF document (*.pdf)"
        )
        return path or None

    @staticmethod
    def _svg_to_pdf(svg_path: Path, pdf_path: Path) -> None:
        from PySide6.QtSvg import QSvgRenderer

        renderer = QSvgRenderer(str(svg_path))
        size = renderer.defaultSize()
        writer = QPdfWriter(str(pdf_path))
        writer.setResolution(96)
        mm = 25.4 / 96
        writer.setPageSize(QPageSize(QSizeF(size.width() * mm, size.height() * mm), QPageSize.Unit.Millimeter))
        writer.setPageMargins(QMarginsF(0, 0, 0, 0), QPageLayout.Unit.Millimeter)
        painter = QPainter(writer)
        try:
            renderer.render(painter, QRectF(0, 0, size.width(), size.height()))
        finally:
            painter.end()

    def _apply_background(self) -> None:
        bg, fg = BACKGROUNDS[self._background]
        self.plot_widget.setBackground(bg)
        for side in ("left", "bottom", "top", "right"):
            axis = self.plot_widget.getAxis(side)
            axis.setPen(fg)
            axis.setTextPen(fg)
        self.cursor_line.setPen(pg.mkPen(fg, width=1))

    def _on_palette_box(self, text: str) -> None:
        if text != self._palette:
            self.set_palette(text)

    def _on_background_box(self, text: str) -> None:
        if text != self._background:
            self.set_background(text)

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
        self._fill_legend()
        self._info.setText(self._message or self._summary)

    def _fill_legend(self) -> None:
        self.legend_list.clear()
        styles = dict(_STYLES)
        for c in self._curves:
            pix = QPixmap(32, 10)
            pix.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pix)
            painter.setPen(pg.mkPen(c.color, width=2, style=styles[c.style]))
            painter.drawLine(0, 5, 32, 5)
            painter.end()
            self.legend_list.addItem(QListWidgetItem(QIcon(pix), c.label))
        self._update_legend_visibility()

    def _update_legend_visibility(self, *_args) -> None:
        """The legend panel takes no room when there is nothing to list or the user collapsed it."""
        shown = self.legend_button.isChecked() and self.legend_list.count() > 0
        self.legend_button.setText("Legend ▾" if self.legend_button.isChecked() else "Legend ▸")
        self.legend_panel.setVisible(shown)
        if shown:
            width = max(self.legend_list.sizeHintForColumn(0) + 24, 120)
            total = max(self.splitter.width(), 400)
            self.splitter.setSizes([total - min(width, 200), min(width, 200)])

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
        colors = _gradient(self._palette, len(columns) if family else len(self._items), self._background == "Black")
        for fi, (label, (entry, ev)) in enumerate(zip(labels, self._items)):
            fps = float(entry.fps) if entry.fps else 1000.0
            for ci, col in enumerate(columns):
                if col not in ev.traces:
                    continue
                y = np.asarray(ev.traces[col], dtype=float)
                if ev.value_types.get(col) is ValueType.ANGLE:
                    y = _unwrap(y)
                color = colors[ci if family else fi]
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
