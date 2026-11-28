"""PoseFilesPanel: the pose-file list of the Kinematics tab (ticket #19 of spec #16)."""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QPoint, QRect, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLayout,
    QLayoutItem,
    QSizePolicy,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from fintrack.core.kinematics import (
    PoseFileEntry,
    PoseFileError,
    discover_pose_files,
    pose_file_fps,
    read_pose_file,
)

if TYPE_CHECKING:
    from fintrack.core import Project

_MAX_FRAME = 10**9


def _key(p: str | os.PathLike) -> str:
    return os.path.normcase(str(Path(p)))


def _ordered(window: tuple[int, int] | None) -> tuple[int, int] | None:
    """A window with start <= end (a reversed one is swapped), or None."""
    if window is None:
        return None
    a, b = int(window[0]), int(window[1])
    return (a, b) if a <= b else (b, a)


class FlowLayout(QLayout):
    """Lays items left to right and wraps them onto more lines as the width shrinks (height-for-width). An item wider
    than the layout is squeezed to the layout's width (a wrapping label then wraps inside it)."""

    def __init__(self, parent: QWidget | None = None, spacing: int = 6):
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._gap = spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item: QLayoutItem) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> QLayoutItem | None:
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int) -> QLayoutItem | None:
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self) -> Qt.Orientation:
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._lay_out(QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._lay_out(rect, apply=True)

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        return size + QSize(m.left() + m.right(), m.top() + m.bottom())

    def _lay_out(self, rect: QRect, apply: bool) -> int:
        m = self.contentsMargins()
        area = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, line_h = area.x(), area.y(), 0
        for item in self._items:
            if item.isEmpty():
                continue
            hint = item.sizeHint()
            w = min(hint.width(), max(area.width(), 1))
            h = item.heightForWidth(w) if item.hasHeightForWidth() else hint.height()
            if x > area.x() and x + w > area.right() + 1:
                x, y, line_h = area.x(), y + line_h + self._gap, 0
            if apply:
                item.setGeometry(QRect(QPoint(x, y), QSize(w, h)))
            x += w + self._gap
            line_h = max(line_h, h)
        return y + line_h - rect.y() + m.bottom()


def _breakable(text: str) -> str:
    """Text with invisible break points after path-ish separators, so a long file name wraps instead of being cut."""
    for sep in "_-./\\":
        text = text.replace(sep, sep + "\u200b")
    return text


def _group(*widgets: QWidget) -> QWidget:
    """Widgets that stay on one line together (a caption and its control)."""
    box = QWidget()
    lay = QHBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    for w in widgets:
        lay.addWidget(w)
    return box


def _caption(text: str, buddy: QWidget) -> QLabel:
    label = QLabel(text)
    label.setBuddy(buddy)
    return label


class PoseFilesPanel(QWidget):
    """One row per project video with a successful run (run chosen from a dropdown) plus added external files."""

    entriesChanged = Signal()

    def __init__(self, project: Project, parent: QWidget | None = None):
        super().__init__(parent)
        self.project = project
        self.ask_fps: Callable[[Path], float | None] = self._ask_fps_dialog
        self._entries: list[PoseFileEntry] = []
        self._runs: dict[str, list[PoseFileEntry]] = {}  # video_id -> successful runs, newest first
        self._relocations: dict[str, tuple[str, str]] = {}  # key(recorded run output) -> (recorded, new path)
        self._ranges: dict[str, tuple[tuple, tuple[int, int] | None]] = {}  # key(path) -> (file stamp, frames)
        self._load()

        outer = QVBoxLayout(self)
        outer.addWidget(QLabel("Pose files"))
        self._rows = QVBoxLayout()
        outer.addLayout(self._rows)
        outer.addStretch(1)
        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #b00020;")
        outer.addWidget(self.error_label)
        self.add_button = QPushButton("Add pose file…")
        self.add_button.clicked.connect(self._browse)
        outer.addWidget(self.add_button)
        self._rebuild()

    # --- state -------------------------------------------------------------------------------------------------

    def _load(self) -> None:
        state = self.project.kinematics_state()
        saved = state.pose_files
        self._relocations = {_key(old): (old, new) for old, new in state.relocations}
        self._runs = {}
        order: list[str] = []
        for e in discover_pose_files(self.project):
            moved = self._relocations.get(_key(e.path))
            if moved is not None:
                e = self._moved_entry(e, Path(moved[1]))
            if e.video_id not in self._runs:
                order.append(e.video_id)
            self._runs.setdefault(e.video_id, []).append(e)
        saved_run = {e.video_id: e for e in saved if e.source == "run"}
        entries = []
        for vid in order:
            runs = self._runs[vid]
            s = saved_run.get(vid)
            chosen = next((r for r in runs if s and r.run_date == s.run_date), runs[0])
            if s:
                chosen = dataclasses.replace(chosen, ticked=s.ticked, window=_ordered(s.window))
            entries.append(chosen)
        entries += [dataclasses.replace(e, window=_ordered(e.window)) for e in saved if e.source != "run"]
        self._entries = entries

    def _save(self) -> None:
        state = self.project.kinematics_state()
        self.project.set_kinematics_state(
            dataclasses.replace(
                state, pose_files=tuple(self._entries), relocations=tuple(self._relocations.values())
            )
        )

    def _moved_entry(self, e: PoseFileEntry, new_path: Path) -> PoseFileEntry:
        """The entry at its new place, with fps re-derived there: the json beside it, else the matching project
        video (a run row's own video), else the fps it already had."""
        fps = pose_file_fps(new_path, self.project)
        if fps is None and e.source == "run" and e.video_id is not None:
            try:
                video_fps = float(self.project.video(e.video_id).fps)
            except Exception:  # noqa: BLE001  # the video may be gone from the project
                video_fps = 0.0
            fps = video_fps if video_fps > 0 else None
        return dataclasses.replace(e, path=new_path, fps=fps if fps is not None else e.fps)

    def _changed(self) -> None:
        self._save()
        self._rebuild()
        self.entriesChanged.emit()

    def _index(self, path: str | os.PathLike) -> int:
        k = _key(path)
        for i, e in enumerate(self._entries):
            if _key(e.path) == k:
                return i
        raise KeyError(str(path))

    def _update(self, key: str | os.PathLike, **changes) -> None:
        i = self._index(key)
        self._entries[i] = dataclasses.replace(self._entries[i], **changes)
        self._changed()

    # --- public seams ------------------------------------------------------------------------------------------

    def entries(self) -> list[PoseFileEntry]:
        return list(self._entries)

    def run_dates(self, video_id: str) -> list[str]:
        return [r.run_date for r in self._runs.get(video_id, [])]

    def choose_run(self, video_id: str, run_date: str) -> None:
        run = next(r for r in self._runs.get(video_id, []) if r.run_date == run_date)
        for i, e in enumerate(self._entries):
            if e.source == "run" and e.video_id == video_id:
                self._entries[i] = dataclasses.replace(run, ticked=e.ticked, window=e.window)
                break
        else:
            raise KeyError(video_id)
        self._changed()

    def add_files(self, paths: Sequence[str | os.PathLike]) -> list[PoseFileEntry]:
        added: list[PoseFileEntry] = []
        errors: list[str] = []
        for raw in paths:
            path = Path(raw)
            if any(_key(e.path) == _key(path) for e in self._entries) or any(_key(a.path) == _key(path) for a in added):
                continue
            try:
                read_pose_file(path)
            except PoseFileError as err:
                errors.append(str(err))
                continue
            except Exception as err:  # noqa: BLE001  # e.g. ValueError from non-numeric cells; never escape the slot
                errors.append(f"Couldn't read {path.name}: {err}")
                continue
            fps = pose_file_fps(path, self.project)
            if fps is None:
                fps = self.ask_fps(path)
            if fps is None:
                continue
            added.append(PoseFileEntry(path=path, source="external", fps=float(fps)))
        self.error_label.setText("\n".join(errors))
        if added:
            self._entries += added
            self._changed()
        return added

    def set_ticked(self, path: str | os.PathLike, on: bool) -> None:
        self._update(path, ticked=bool(on))

    def set_window(self, path: str | os.PathLike, window: tuple[int, int] | None) -> None:
        """Set the frame window; start <= end always holds and, when the file can be read, both ends are clamped to
        the recording's first..last frame."""
        window = _ordered(window)
        rng = self.frame_range(path) if window is not None else None
        if window is not None and rng is not None:
            lo, hi = rng
            window = (min(max(window[0], lo), hi), min(max(window[1], lo), hi))
        self._update(path, window=window)

    def frame_range(self, path: str | os.PathLike) -> tuple[int, int] | None:
        """(first, last) frame number of the pose file, or None when it can't be read. Cached per file version."""
        p = Path(path)
        try:
            st = p.stat()
        except OSError:
            return None
        stamp = (st.st_mtime_ns, st.st_size)
        cached = self._ranges.get(_key(p))
        if cached is not None and cached[0] == stamp:
            return cached[1]
        try:
            frames = read_pose_file(p).frames
            rng = (int(frames.min()), int(frames.max())) if len(frames) else None
        except Exception:  # noqa: BLE001  # unreadable: no range to clamp to
            rng = None
        self._ranges[_key(p)] = (stamp, rng)
        return rng

    def _window_toggled(self, path: Path, on: bool) -> None:
        """Ticking "Window" starts from the whole recording; a file without a readable range keeps no window."""
        if not on:
            self.set_window(path, None)
            return
        rng = self.frame_range(path)
        if rng is None:
            self._rebuild()
            return
        self.set_window(path, rng)

    def set_likelihood_cutoff(self, path: str | os.PathLike, value: float | None) -> None:
        self._update(path, likelihood_cutoff=None if value is None else float(value))

    def remove(self, path: str | os.PathLike) -> None:
        del self._entries[self._index(path)]
        self._changed()

    def relocate(self, path: str | os.PathLike, new_path: str | os.PathLike) -> None:
        """Point a row at the file's new place. fps is re-derived there; a run row's move is remembered in the
        project so the run history (which still names the old place) is corrected on every load."""
        i = self._index(path)
        e = self._entries[i]
        new = Path(new_path)
        moved = self._moved_entry(e, new)
        if e.source == "run":
            recorded = next((old for old, cur in self._relocations.values() if _key(cur) == _key(e.path)), str(e.path))
            self._relocations[_key(recorded)] = (recorded, str(new))
            runs = self._runs.get(e.video_id, [])
            for k, r in enumerate(runs):
                if r.run_date == e.run_date:
                    runs[k] = dataclasses.replace(r, path=new, fps=moved.fps)
        self._entries[i] = moved
        self._changed()

    def is_missing(self, path: str | os.PathLike) -> bool:
        return not Path(path).is_file()

    # --- dialogs -----------------------------------------------------------------------------------------------

    def _ask_fps_dialog(self, path: Path) -> float | None:
        value, ok = QInputDialog.getDouble(
            self, "Frame rate", f"Frame rate (fps) of the video behind {path.name}:", 100.0, 0.001, 100000.0, 3
        )
        return value if ok else None

    def _browse(self) -> None:
        names, _ = QFileDialog.getOpenFileNames(self, "Add pose file", "", "Pose files (*.h5 *.csv);;All files (*)")
        if names:
            self.add_files(names)

    def _relocate_dialog(self, path: Path) -> None:
        name, _ = QFileDialog.getOpenFileName(
            self, f"Locate {path.name}", str(path.parent), "Pose files (*.h5 *.csv);;All files (*)"
        )
        if name:
            self.relocate(path, name)

    # --- rows --------------------------------------------------------------------------------------------------

    def _rebuild(self) -> None:
        while self._rows.count():
            item = self._rows.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        for e in self._entries:
            self._rows.addWidget(self._row(e))

    def _row(self, e: PoseFileEntry) -> QWidget:
        row = QWidget()
        row.setObjectName("poseFileRow")
        lay = FlowLayout(row)
        path = e.path
        tick = QCheckBox()
        tick.setChecked(e.ticked)
        tick.setToolTip("Include this file")
        tick.toggled.connect(lambda on, p=path: self.set_ticked(p, on))
        label = path.name
        if e.source == "run":
            try:
                label = self.project.video(e.video_id).path.name
            except Exception:
                label = e.video_id or path.name
        name = QLabel(_breakable(label))
        name.setObjectName("poseFileName")
        name.setWordWrap(True)
        name.setToolTip(str(path))
        name.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        lay.addWidget(_group(tick, name))
        if e.source == "run":
            combo = QComboBox()
            dates = self.run_dates(e.video_id)
            combo.addItems(dates)
            if e.run_date in dates:
                combo.setCurrentIndex(dates.index(e.run_date))
            combo.activated.connect(lambda i, v=e.video_id, d=dates: self.choose_run(v, d[i]))
            lay.addWidget(_group(_caption("Run:", combo), combo))
        win = QCheckBox("Window")
        win.setChecked(e.window is not None)
        start, end = QSpinBox(), QSpinBox()
        lo, hi = 0, _MAX_FRAME
        if e.window is not None:
            lo, hi = self.frame_range(path) or (lo, hi)
        for s in (start, end):
            s.setRange(lo, hi)
            s.setEnabled(e.window is not None)
        if e.window is not None:
            start.setValue(e.window[0])
            end.setValue(e.window[1])
            start.setMaximum(end.value())  # keep start <= end while editing
            end.setMinimum(start.value())
        start.valueChanged.connect(lambda v: end.setMinimum(v))
        end.valueChanged.connect(lambda v: start.setMaximum(v))

        def window_changed(*_):
            if win.isChecked():
                self.set_window(path, (start.value(), end.value()))

        win.toggled.connect(lambda on, p=path: self._window_toggled(p, on))
        start.editingFinished.connect(window_changed)
        end.editingFinished.connect(window_changed)
        lay.addWidget(win)
        lay.addWidget(_group(_caption("From frame:", start), start))
        lay.addWidget(_group(_caption("To frame:", end), end))
        if e.source == "external":
            cut = QCheckBox("Use cut-off")
            cut.setChecked(e.likelihood_cutoff is not None)
            spin = QDoubleSpinBox()
            spin.setRange(0.0, 1.0)
            spin.setSingleStep(0.05)
            spin.setEnabled(e.likelihood_cutoff is not None)
            spin.setValue(e.likelihood_cutoff if e.likelihood_cutoff is not None else 0.5)

            def cut_changed(*_):
                self.set_likelihood_cutoff(path, spin.value() if cut.isChecked() else None)

            cut.toggled.connect(cut_changed)
            spin.editingFinished.connect(cut_changed)
            lay.addWidget(cut)
            lay.addWidget(_group(_caption("Likelihood cut-off:", spin), spin))
        if self.is_missing(path):
            lay.addWidget(QLabel("missing"))
            reloc = QPushButton("Relocate")
            reloc.clicked.connect(lambda _=False, p=path: self._relocate_dialog(p))
            lay.addWidget(reloc)
        if e.source == "external":
            rm = QPushButton("Remove")
            rm.clicked.connect(lambda _=False, p=path: self.remove(p))
            lay.addWidget(rm)
        return row
