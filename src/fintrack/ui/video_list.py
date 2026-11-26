"""Ticked video list of a project: add, remove, relocate, tick and select videos (ticket #3)."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fintrack.core import VIDEO_EXTENSIONS, Project, VideoError
from fintrack.ui.status import SAVE_ERRORS, show_status

COLUMNS = ("Video", "Frames", "FPS", "Size", "Status")
_ID_ROLE = Qt.ItemDataRole.UserRole
_FILTER = "Videos (" + " ".join(f"*{ext}" for ext in VIDEO_EXTENSIONS) + ")"


class VideoListWidget(QWidget):
    currentVideoChanged = Signal(object)  # video_id str, or None
    tickedChanged = Signal(list)  # list[str]
    videosChanged = Signal()  # videos added, removed or relocated through this widget

    def __init__(self, project: Project, parent=None):
        super().__init__(parent)
        self.project = project
        self.tree = QTreeWidget(self)
        self.tree.setColumnCount(len(COLUMNS))
        self.tree.setHeaderLabels(list(COLUMNS))
        self.tree.setRootIsDecorated(False)
        self.tree.setSelectionMode(QTreeWidget.SelectionMode.ExtendedSelection)
        self.warning_label = QLabel(self)
        self.warning_label.setWordWrap(True)
        self.warning_label.setStyleSheet("color: #b00020;")
        self.warning_label.hide()
        self.add_button = QPushButton("Add videos…", self)
        self.remove_button = QPushButton("Remove", self)
        self.relocate_button = QPushButton("Relocate…", self)
        self.tick_all_box = QCheckBox("Tick all", self)

        buttons = QHBoxLayout()
        for w in (self.add_button, self.remove_button, self.relocate_button):
            buttons.addWidget(w)
        layout = QVBoxLayout(self)
        layout.addLayout(buttons)
        layout.addWidget(self.tick_all_box)
        layout.addWidget(self.tree, 1)
        layout.addWidget(self.warning_label)

        self._current: str | None = None
        self._last_ticked: list[str] = []
        self._missing: set[str] = set()
        self.refresh()

        self.tree.currentItemChanged.connect(self._on_current_item_changed)
        self.tree.itemChanged.connect(self._on_item_changed)
        self.add_button.clicked.connect(self._choose_and_add)
        self.remove_button.clicked.connect(self._remove_selected)
        self.relocate_button.clicked.connect(self._choose_and_relocate)
        self.tick_all_box.clicked.connect(self.tick_all)

    # --- content -----------------------------------------------------------
    def refresh(self) -> None:
        """Rebuild the rows from the project, keeping ticks and the current video."""
        ticked = set(self.ticked_ids())
        previous = self._current
        entries = self.project.videos()
        with QSignalBlocker(self.tree):
            self.tree.clear()
            red = QBrush(QColor("#c00000"))
            for e in entries:
                item = QTreeWidgetItem(self.tree)
                item.setData(0, _ID_ROLE, e.video_id)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                state = Qt.CheckState.Checked if e.video_id in ticked else Qt.CheckState.Unchecked
                item.setCheckState(0, state)
                item.setText(0, e.video_id)
                item.setToolTip(0, str(e.path))
                item.setText(1, str(e.n_frames))
                item.setText(2, f"{e.fps:g}")
                item.setText(3, f"{e.width}×{e.height}")
                if e.missing:
                    item.setText(4, "missing")
                    item.setForeground(4, red)
            ids = [e.video_id for e in entries]
            self._current = previous if previous in ids else None
            if self._current is not None:
                self.tree.setCurrentItem(self._item(self._current))
        self._missing = {e.video_id for e in entries if e.missing}
        names = [e.video_id for e in entries if e.missing]
        if names:
            self._warn(f"{len(names)} video(s) not found: {', '.join(names)}. Select one and click Relocate…")
        else:
            self._warn("")
        self._update_buttons()
        self._emit_ticked_if_changed()
        if self._current != previous:
            self.currentVideoChanged.emit(self._current)

    def _save_failed(self, exc: Exception) -> None:
        message = f"Could not save the project: {exc}"
        self._warn(message)
        show_status(self, message)

    def _warn(self, text: str) -> None:
        self.warning_label.setText(text)
        self.warning_label.setVisible(bool(text))

    def _item(self, video_id: str) -> QTreeWidgetItem | None:
        for i in range(self.tree.topLevelItemCount()):
            item = self.tree.topLevelItem(i)
            if item.data(0, _ID_ROLE) == video_id:
                return item
        return None

    def _update_buttons(self) -> None:
        self.relocate_button.setEnabled(self._current in self._missing)
        self.remove_button.setEnabled(self.tree.topLevelItemCount() > 0)

    # --- actions -----------------------------------------------------------
    def add_paths(self, paths: Sequence[str | os.PathLike]) -> list[str]:
        try:
            ids = self.project.add_videos(paths)
        except VideoError as exc:
            self._warn(str(exc))
            return []
        except SAVE_ERRORS as exc:
            self._save_failed(exc)
            ids = []
        self.refresh()
        self.videosChanged.emit()
        return ids

    def relocate(self, video_id: str, new_path: str | os.PathLike) -> None:
        try:
            self.project.relink_video(video_id, new_path)
        except VideoError as exc:
            self._warn(str(exc))
            return
        except SAVE_ERRORS as exc:
            self._save_failed(exc)
        self.refresh()
        if self._current == video_id:  # let the workspace reopen the now-present video
            self.currentVideoChanged.emit(video_id)
        self.videosChanged.emit()

    def remove(self, video_ids: Sequence[str]) -> None:
        for vid in video_ids:
            try:
                self.project.remove_video(vid)
            except SAVE_ERRORS as exc:
                self._save_failed(exc)
                break
        self.refresh()
        self.videosChanged.emit()

    def _choose_and_add(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Add videos", "", _FILTER)
        if files:
            self.add_paths(files)

    def _choose_and_relocate(self) -> None:
        if self._current is None:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Relocate video", "", _FILTER)
        if path:
            self.relocate(self._current, path)

    def _remove_selected(self) -> None:
        ids = [i.data(0, _ID_ROLE) for i in self.tree.selectedItems()]
        if not ids and self._current is not None:
            ids = [self._current]
        self.remove(ids)

    # --- ticks and selection -----------------------------------------------
    def ticked_ids(self) -> list[str]:
        out = []
        for i in range(self.tree.topLevelItemCount()):
            item = self.tree.topLevelItem(i)
            if item.checkState(0) == Qt.CheckState.Checked:
                out.append(item.data(0, _ID_ROLE))
        return out

    def set_ticked(self, video_ids: Iterable[str]) -> None:
        wanted = set(video_ids)
        with QSignalBlocker(self.tree):
            for i in range(self.tree.topLevelItemCount()):
                item = self.tree.topLevelItem(i)
                on = item.data(0, _ID_ROLE) in wanted
                item.setCheckState(0, Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
        self._emit_ticked_if_changed()

    def tick_all(self, on: bool = True) -> None:
        ids = [self.tree.topLevelItem(i).data(0, _ID_ROLE) for i in range(self.tree.topLevelItemCount())]
        self.set_ticked(ids if on else [])
        with QSignalBlocker(self.tick_all_box):
            self.tick_all_box.setChecked(bool(on))

    def _emit_ticked_if_changed(self) -> None:
        now = self.ticked_ids()
        if now != self._last_ticked:
            self._last_ticked = now
            self.tickedChanged.emit(now)

    def _on_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if column == 0:
            self._emit_ticked_if_changed()

    def current_id(self) -> str | None:
        return self._current

    def set_current(self, video_id: str | None) -> None:
        """Select a video; None clears the selection."""
        if video_id is None:
            self.tree.setCurrentItem(None)
            return
        item = self._item(video_id)
        if item is not None:
            self.tree.setCurrentItem(item)

    def _on_current_item_changed(self, item: QTreeWidgetItem | None, _previous) -> None:
        self._current = None if item is None else item.data(0, _ID_ROLE)
        self._update_buttons()
        self.currentVideoChanged.emit(self._current)
