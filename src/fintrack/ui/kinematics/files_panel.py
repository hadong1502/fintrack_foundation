"""PoseFilesPanel: the pose-file list of the Kinematics tab (ticket #19 of spec #16)."""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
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


class PoseFilesPanel(QWidget):
    """One row per project video with a successful run (run chosen from a dropdown) plus added external files."""

    entriesChanged = Signal()

    def __init__(self, project: Project, parent: QWidget | None = None):
        super().__init__(parent)
        self.project = project
        self.ask_fps: Callable[[Path], float | None] = self._ask_fps_dialog
        self._entries: list[PoseFileEntry] = []
        self._runs: dict[str, list[PoseFileEntry]] = {}  # video_id -> successful runs, newest first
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
        saved = self.project.kinematics_state().pose_files
        self._runs = {}
        order: list[str] = []
        for e in discover_pose_files(self.project):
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
                chosen = dataclasses.replace(chosen, ticked=s.ticked, window=s.window)
            entries.append(chosen)
        entries += [e for e in saved if e.source != "run"]
        self._entries = entries

    def _save(self) -> None:
        state = self.project.kinematics_state()
        self.project.set_kinematics_state(dataclasses.replace(state, pose_files=tuple(self._entries)))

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
        self._update(path, window=None if window is None else (int(window[0]), int(window[1])))

    def set_likelihood_cutoff(self, path: str | os.PathLike, value: float | None) -> None:
        self._update(path, likelihood_cutoff=None if value is None else float(value))

    def remove(self, path: str | os.PathLike) -> None:
        del self._entries[self._index(path)]
        self._changed()

    def relocate(self, path: str | os.PathLike, new_path: str | os.PathLike) -> None:
        self._update(path, path=Path(new_path))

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
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        path = e.path
        tick = QCheckBox()
        tick.setChecked(e.ticked)
        tick.toggled.connect(lambda on, p=path: self.set_ticked(p, on))
        lay.addWidget(tick)
        label = path.name
        if e.source == "run":
            try:
                label = self.project.video(e.video_id).path.name
            except Exception:
                label = e.video_id or path.name
        name = QLabel(label)
        name.setToolTip(str(path))
        lay.addWidget(name, 1)
        if e.source == "run":
            combo = QComboBox()
            dates = self.run_dates(e.video_id)
            combo.addItems(dates)
            if e.run_date in dates:
                combo.setCurrentIndex(dates.index(e.run_date))
            combo.activated.connect(lambda i, v=e.video_id, d=dates: self.choose_run(v, d[i]))
            lay.addWidget(combo)
        win = QCheckBox("Window")
        win.setChecked(e.window is not None)
        start, end = QSpinBox(), QSpinBox()
        for s in (start, end):
            s.setRange(0, _MAX_FRAME)
            s.setEnabled(e.window is not None)
        if e.window is not None:
            start.setValue(e.window[0])
            end.setValue(e.window[1])

        def window_changed(*_):
            self.set_window(path, (start.value(), end.value()) if win.isChecked() else None)

        win.toggled.connect(window_changed)
        start.editingFinished.connect(window_changed)
        end.editingFinished.connect(window_changed)
        for w in (win, start, end):
            lay.addWidget(w)
        if e.source == "external":
            cut = QCheckBox("Cut-off")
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
            lay.addWidget(spin)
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
