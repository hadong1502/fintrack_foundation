"""Labeling window: place the 12 keypoints on chosen frames (ticket #10)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QKeyEvent, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from fintrack.core import (
    KEYPOINT_COLORS,
    KEYPOINTS,
    Pose,
    Predictor,
    Project,
    apply_recipe,
    crop_offset,
    eye_sides_swapped,
    tail_chain_search,
)
from fintrack.ui.label_view import LabelView

EYE_WARNING = "Eye sides look swapped: with the head pointing left, eye_left should be the lower eye."
_NOT_VISIBLE = " (not visible)"
LEGEND = (
    "Click place · Drag move · X not visible · Enter accept · ←/→ or A/D frame · ↑/↓ keypoint · "
    "T original · +/−/0 zoom · Ctrl+S save"
)
STATE_LABELED = "labeled"
STATE_PREDICTION = "prediction only — press Enter to accept"
STATE_EMPTY = "no labels"


@dataclass
class _Work:
    """One item's working pose. `edited` items are the ones written on save."""

    xy: np.ndarray
    edited: bool = False
    hidden: set[str] = field(default_factory=set)  # keypoints deliberately marked not visible
    source: str = "empty"  # "saved" (from disk or written), "prediction" or "empty"
    note: str | None = None  # why this frame's prediction failed


class LabelingWindow(QWidget):
    labelsSaved = Signal(str)  # a video's labels were written (Ctrl+S, moving to another video, closing)
    closed = Signal()  # the window closed (after saving)

    def __init__(
        self,
        project: Project,
        items: Sequence[tuple[str, int]],
        predictor: Predictor | None = None,
        tail_chain: bool = True,
        parent=None,
        *,
        model_message: str | None = None,
    ):
        super().__init__(parent)
        if not items:
            raise ValueError("LabelingWindow needs at least one (video_id, frame) item")
        self.setWindowFlag(Qt.Window, True)
        self.setWindowTitle("Label frames")
        self.project = project
        self.items = [(str(v), int(f)) for v, f in items]
        self.predictor = predictor  # pre-fills frames lazily; None: frames start empty
        self.tail_chain = tail_chain
        self.model_message = model_message
        self.index = 0
        self.selected: str | None = KEYPOINTS[0]
        self.showing_original = False
        self._work: dict[int, _Work] = {}
        self._saved: dict[str, dict[int, Pose]] = {}  # video -> labels on disk (merged into on save)
        self._sources: dict[str, object] = {}
        self._frame_recipe = None  # the recipe the shown frame was built with
        self._frame_error: str | None = None  # why the current item's frame cannot be shown
        self._shown = False
        self._backgrounds: dict[str, np.ndarray] = {}
        self._save_error: str | None = None
        self.confirm_discard: Callable[[str], bool] = self._ask_discard

        self.view = LabelView()
        self.keypoint_list = QListWidget()
        self.keypoint_list.setFocusPolicy(Qt.NoFocus)
        for name in KEYPOINTS:
            row = QListWidgetItem(name)
            row.setData(Qt.ItemDataRole.UserRole, name)
            swatch = QPixmap(12, 12)
            swatch.fill(QColor(*KEYPOINT_COLORS[name]))
            row.setIcon(QIcon(swatch))
            self.keypoint_list.addItem(row)
        self.eye_warning = QLabel(EYE_WARNING)
        self.eye_warning.setWordWrap(True)
        self.eye_warning.setStyleSheet("color: #b45309;")
        self.swap_eyes_button = QPushButton("Swap eyes")
        self.swap_eyes_button.setFocusPolicy(Qt.NoFocus)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.legend_label = QLabel(LEGEND)
        self.legend_label.setWordWrap(True)
        self.prev_button = QPushButton("Previous")
        self.next_button = QPushButton("Next")
        self.original_button = QPushButton("Show original")
        self.original_button.setCheckable(True)
        self.accept_button = QPushButton("Accept frame")
        for b in (self.prev_button, self.next_button, self.original_button, self.accept_button):
            b.setFocusPolicy(Qt.NoFocus)

        side = QVBoxLayout()
        side.addWidget(self.keypoint_list, 1)
        side.addWidget(self.eye_warning)
        side.addWidget(self.swap_eyes_button)
        body = QHBoxLayout()
        body.addWidget(self.view, 1)
        body.addLayout(side)
        buttons = QHBoxLayout()
        for b in (self.prev_button, self.next_button, self.original_button, self.accept_button):
            buttons.addWidget(b)
        layout = QVBoxLayout(self)
        layout.addWidget(self.status_label)
        layout.addLayout(body, 1)
        layout.addLayout(buttons)
        layout.addWidget(self.legend_label)

        self.view.pointPlaced.connect(self._on_placed)
        self.view.pointMoved.connect(self._on_moved)
        self.view.pointSelected.connect(self._select)
        self.keypoint_list.itemClicked.connect(lambda row: self._select(row.data(Qt.ItemDataRole.UserRole)))
        self.swap_eyes_button.clicked.connect(self.swap_eyes)
        self.prev_button.clicked.connect(lambda: self.go_to(self.index - 1))
        self.next_button.clicked.connect(lambda: self.go_to(self.index + 1))
        self.original_button.clicked.connect(self.toggle_original)
        self.accept_button.clicked.connect(self.accept_frame)
        self.view.setFocus()
        self.go_to(0)

    # -- state -----------------------------------------------------------------------------------------------
    def _current(self) -> _Work:
        work = self._work.get(self.index)
        if work is None:
            video, frame = self.items[self.index]
            saved = self._saved_labels(video).get(frame)
            if saved is not None:
                work = _Work(
                    xy=saved.xy.copy(), hidden={n for n, v in zip(KEYPOINTS, saved.visible) if not v}, source="saved"
                )
            elif self._frame_error:
                work = _Work(xy=Pose.empty().xy.copy())  # nothing to predict on a frame that cannot be read
            else:
                work = self._predicted_work(video, frame)
            self._work[self.index] = work
        return work

    def _predicted_work(self, video: str, frame: int) -> _Work:
        """The model's pose for the adjusted frame in original pixels; empty (with a note) when it cannot run."""
        if self.predictor is None:
            return _Work(xy=Pose.empty().xy.copy())
        try:
            source = self._source(video)
            recipe = self._frame_recipe or self.project.recipe(video)
            background = None
            if recipe.motion_view:
                if video not in self._backgrounds:
                    self._backgrounds[video] = self.project.background(video)
                background = self._backgrounds[video]
            adjusted = apply_recipe(source.frame(frame), recipe, background)
            (prediction,) = self.predictor.predict(
                [adjusted], return_scoremaps=self.tail_chain, offset=crop_offset(recipe)
            )
            pose = tail_chain_search(prediction.scoremaps) if self.tail_chain else prediction.pose
            return _Work(xy=np.array(pose.xy, float), source="prediction")
        except Exception as exc:  # noqa: BLE001 - any model problem leaves the frame empty, with a message
            return _Work(xy=Pose.empty().xy.copy(), note=str(exc) or type(exc).__name__)

    def _source(self, video: str):
        if video not in self._sources:
            self._sources[video] = self.project.open_video(video)
        return self._sources[video]

    def _saved_labels(self, video: str) -> dict[int, Pose]:
        if video not in self._saved:
            self._saved[video] = self.project.labels(video)
        return self._saved[video]

    def pose(self) -> Pose:
        return Pose(xy=self._current().xy.copy())

    def _origin(self) -> tuple[float, float]:
        if self.showing_original:
            return (0.0, 0.0)
        if self._frame_recipe is None:
            return (0.0, 0.0)
        return tuple(float(v) for v in crop_offset(self._frame_recipe))

    # -- display ---------------------------------------------------------------------------------------------
    def _refresh_frame(self) -> None:
        """Shows the current item's frame (the recipe is read afresh); on failure shows a message instead."""
        video, frame = self.items[self.index]
        self._frame_error = None
        try:
            source = self._source(video)
            self.view.original_size = (int(source.width), int(source.height))
            raw = source.frame(frame)
            self._frame_recipe = self.project.recipe(video)
            if self.showing_original:
                self.view.set_frame(raw)
            else:
                recipe = self._frame_recipe
                background = None
                if recipe.motion_view:
                    if video not in self._backgrounds:
                        self._backgrounds[video] = self.project.background(video)
                    background = self._backgrounds[video]
                self.view.set_frame(apply_recipe(raw, recipe, background))
        except Exception as exc:  # noqa: BLE001 - VideoError, a bad frame index, a decoding problem ...
            self._frame_error = f"Cannot show {video} frame {frame}: {exc}"
            self._frame_recipe = None
            self.view.show_message(self._frame_error)

    def _refresh(self) -> None:
        work = self._current()
        pose = Pose(xy=work.xy)
        self.view.set_pose(pose, self._origin(), self.selected)
        for i, name in enumerate(KEYPOINTS):
            row = self.keypoint_list.item(i)
            missing = bool(np.isnan(work.xy[i]).any())
            row.setText(name + (_NOT_VISIBLE if missing and name in work.hidden else ""))
            font = row.font()
            font.setBold(name == self.selected)
            row.setFont(font)
        self.keypoint_list.blockSignals(True)
        self.keypoint_list.setCurrentRow(KEYPOINTS.index(self.selected) if self.selected else -1)
        self.keypoint_list.blockSignals(False)
        swapped = eye_sides_swapped(pose) is True
        self.eye_warning.setVisible(swapped)
        self.swap_eyes_button.setVisible(swapped)
        video, frame = self.items[self.index]
        text = f"{video} frame {frame} ({self.index + 1}/{len(self.items)})"
        if self._frame_error:
            text += f"\n{self._frame_error}"
        else:
            text += f" - {self._state(work)}"
        reason = self.model_message or work.note
        if reason and not self._frame_error:
            text += f"\nNo model prediction: {reason}"
        if self._save_error:
            text += f"\n{self._save_error}"
        self.status_label.setText(text)

    def _state(self, work: _Work) -> str:
        if work.edited or work.source == "saved":
            return STATE_LABELED
        if work.source == "prediction" and np.isfinite(work.xy).any():
            return STATE_PREDICTION
        return STATE_EMPTY

    # -- navigation ------------------------------------------------------------------------------------------
    def go_to(self, index: int) -> None:
        index = max(0, min(len(self.items) - 1, int(index)))
        self._save_error = None
        if self._shown and self.items[index][0] != self.items[self.index][0]:
            self._save_video(self.items[self.index][0])  # on failure: message in the status line, navigation goes on
        self.index = index
        self._shown = True
        self._refresh_frame()
        work = self._current()
        missing = [n for i, n in enumerate(KEYPOINTS) if np.isnan(work.xy[i]).any()]
        self.selected = missing[0] if missing else KEYPOINTS[0]
        self._refresh()

    def _select(self, name: str | None) -> None:
        self.selected = name
        self._refresh()

    def _step_keypoint(self, step: int) -> None:
        if self.selected is None:
            self._select(KEYPOINTS[0] if step > 0 else KEYPOINTS[-1])
        else:
            self._select(KEYPOINTS[(KEYPOINTS.index(self.selected) + step) % len(KEYPOINTS)])

    @staticmethod
    def _next_after(name: str) -> str | None:
        i = KEYPOINTS.index(name) + 1
        return KEYPOINTS[i] if i < len(KEYPOINTS) else None

    # -- editing ---------------------------------------------------------------------------------------------
    def _on_placed(self, name: str, x: float, y: float) -> None:
        if self._frame_error:
            return
        self._set_point(name, x, y)
        self.selected = self._next_after(name)
        self._refresh()

    def _on_moved(self, name: str, x: float, y: float) -> None:
        if self._frame_error:
            return
        self._set_point(name, x, y)
        self._refresh()

    def _set_point(self, name: str, x: float, y: float) -> None:
        work = self._current()
        work.xy[KEYPOINTS.index(name)] = (x, y)
        work.hidden.discard(name)
        work.edited = True

    def mark_not_visible(self) -> None:
        if self.selected is None or self._frame_error:
            return
        work = self._current()
        work.xy[KEYPOINTS.index(self.selected)] = np.nan
        work.hidden.add(self.selected)
        work.edited = True
        self.selected = self._next_after(self.selected)
        self._refresh()

    def swap_eyes(self) -> None:
        if self._frame_error:
            return
        work = self._current()
        work.xy[[0, 1]] = work.xy[[1, 0]]
        if (KEYPOINTS[0] in work.hidden) != (KEYPOINTS[1] in work.hidden):
            work.hidden ^= {KEYPOINTS[0], KEYPOINTS[1]}
        work.edited = True
        self._refresh()

    def accept_frame(self) -> None:
        """Marks the shown frame labeled as it is (pre-filled points included); nothing to accept on an empty frame."""
        work = self._current()
        if not self._frame_error and np.isfinite(work.xy).any():
            work.edited = True
            self._refresh()

    def toggle_original(self) -> None:
        self.showing_original = not self.showing_original
        self.original_button.setChecked(self.showing_original)
        self._refresh_frame()
        self._refresh()

    # -- keys ------------------------------------------------------------------------------------------------
    def keyPressEvent(self, event: QKeyEvent) -> None:
        key, mods = event.key(), event.modifiers()
        if key == Qt.Key_S and mods & Qt.ControlModifier:
            self.save()
        elif mods & (Qt.ControlModifier | Qt.AltModifier):
            event.ignore()
            return
        elif key in (Qt.Key_Right, Qt.Key_D):
            self.go_to(self.index + 1)
        elif key in (Qt.Key_Left, Qt.Key_A):
            self.go_to(self.index - 1)
        elif key == Qt.Key_Down or (key == Qt.Key_Tab and not mods & Qt.ShiftModifier):
            self._step_keypoint(1)
        elif key in (Qt.Key_Up, Qt.Key_Backtab) or key == Qt.Key_Tab:
            self._step_keypoint(-1)
        elif key in (Qt.Key_Return, Qt.Key_Enter):
            self.accept_frame()
        elif key == Qt.Key_X:
            self.mark_not_visible()
        elif key == Qt.Key_T:
            self.toggle_original()
        elif key in (Qt.Key_Plus, Qt.Key_Equal):
            self.view.zoom(1)
        elif key == Qt.Key_Minus:
            self.view.zoom(-1)
        elif key == Qt.Key_0:
            self.view.fit()
        else:
            super().keyPressEvent(event)
            return
        event.accept()

    # -- saving ----------------------------------------------------------------------------------------------
    def _save_video(self, video: str) -> bool:
        """Writes the video's edited frames, merged with its saved labels. False (edits kept) when writing fails."""
        edited = {
            self.items[i][1]: Pose(xy=w.xy.copy())
            for i, w in self._work.items()
            if w.edited and self.items[i][0] == video
        }
        if not edited:
            return True  # never save an unedited video: an empty label set would delete its folder
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            # re-read the labels on disk: another window may have saved frames since this one opened, and only the
            # frames edited here may change
            disk = self.project.labels(video)
            merged = dict(disk)
            merged.update(edited)
            self.project.save_labels(video, merged)
            # an approved frame changed here needs review again (= save_labels(..., review_changed=True), done as a
            # second call so save_labels keeps its two-argument call shape)
            self.project.reset_changed_approvals(video, disk, edited)
        except Exception as exc:  # noqa: BLE001 - shown in the status line; edits stay in memory for the next save
            self._save_error = f"Could not save labels: {exc}"
            return False
        finally:
            QApplication.restoreOverrideCursor()
        self._saved[video] = merged
        for i, w in self._work.items():
            if self.items[i][0] == video and w.edited:
                w.edited = False
                w.source = "saved"
        self.labelsSaved.emit(video)
        return True

    def save(self) -> bool:
        """Saves every edited video; False when any save failed (message in status_label, edits kept)."""
        self._save_error = None
        ok = True
        for video in dict.fromkeys(v for v, _ in self.items):
            ok = self._save_video(video) and ok
        self._refresh()
        return ok

    def _ask_discard(self, reason: str) -> bool:
        box = QMessageBox(QMessageBox.Question, "Close without saving?", f"{reason}\n\nClose without saving?",
                          QMessageBox.Yes | QMessageBox.No, self)
        box.setDefaultButton(QMessageBox.No)
        return box.exec() == QMessageBox.Yes

    def closeEvent(self, event) -> None:
        if not self.save() and not self.confirm_discard(self._save_error or "Could not save labels."):
            event.ignore()
            return
        for source in self._sources.values():
            source.close()
        self._sources.clear()
        super().closeEvent(event)
        self.closed.emit()
