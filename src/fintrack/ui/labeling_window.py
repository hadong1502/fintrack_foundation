"""Labeling window: place the 12 keypoints on chosen frames (ticket #10)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QKeyEvent, QPixmap
from PySide6.QtWidgets import (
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


@dataclass
class _Work:
    """One item's working pose. `edited` items are the ones written on save."""

    xy: np.ndarray
    edited: bool = False
    hidden: set[str] = field(default_factory=set)  # keypoints deliberately marked not visible


class LabelingWindow(QWidget):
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
        self._recipes: dict[str, object] = {}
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

        side = QVBoxLayout()
        side.addWidget(self.keypoint_list, 1)
        side.addWidget(self.eye_warning)
        side.addWidget(self.swap_eyes_button)
        body = QHBoxLayout()
        body.addWidget(self.view, 1)
        body.addLayout(side)
        layout = QVBoxLayout(self)
        layout.addWidget(self.status_label)
        layout.addLayout(body, 1)

        self.view.pointPlaced.connect(self._on_placed)
        self.view.pointMoved.connect(self._on_moved)
        self.view.pointSelected.connect(self._select)
        self.keypoint_list.itemClicked.connect(lambda row: self._select(row.data(Qt.ItemDataRole.UserRole)))
        self.swap_eyes_button.clicked.connect(self.swap_eyes)
        self.view.setFocus()
        self.go_to(0)

    # -- state -----------------------------------------------------------------------------------------------
    def _current(self) -> _Work:
        work = self._work.get(self.index)
        if work is None:
            video, frame = self.items[self.index]
            saved = self._saved_labels(video).get(frame)
            if saved is not None:
                work = _Work(xy=saved.xy.copy(), hidden={n for n, v in zip(KEYPOINTS, saved.visible) if not v})
            else:
                work = _Work(xy=self._predicted_xy(video, frame))
            self._work[self.index] = work
        return work

    def _predicted_xy(self, video: str, frame: int) -> np.ndarray:
        """The model's pose for the adjusted frame in original pixels; all-NaN (and a message) when it cannot run."""
        empty = Pose.empty().xy.copy()
        if self.predictor is None:
            return empty
        try:
            source = self._source(video)
            recipe = self._recipe(video)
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
            return np.array(pose.xy, float)
        except Exception as exc:  # noqa: BLE001 - any model problem leaves the frame empty, with a message
            self.model_message = str(exc) or type(exc).__name__
            return empty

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

    def _recipe(self, video: str):
        if video not in self._recipes:
            self._recipes[video] = self.project.recipe(video)
        return self._recipes[video]

    def _origin(self) -> tuple[float, float]:
        if self.showing_original:
            return (0.0, 0.0)
        video, _ = self.items[self.index]
        return tuple(float(v) for v in crop_offset(self._recipe(video)))

    # -- display ---------------------------------------------------------------------------------------------
    def _refresh_frame(self) -> None:
        video, frame = self.items[self.index]
        source = self._source(video)
        self.view.original_size = (int(source.width), int(source.height))
        raw = source.frame(frame)
        if self.showing_original:
            self.view.set_frame(raw)
        else:
            recipe = self._recipe(video)
            background = None
            if recipe.motion_view:
                if video not in self._backgrounds:
                    self._backgrounds[video] = self.project.background(video)
                background = self._backgrounds[video]
            self.view.set_frame(apply_recipe(raw, recipe, background))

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
        if self.model_message:
            text += f"\nNo model prediction: {self.model_message}"
        if self._save_error:
            text += f"\n{self._save_error}"
        self.status_label.setText(text)

    # -- navigation ------------------------------------------------------------------------------------------
    def go_to(self, index: int) -> None:
        index = max(0, min(len(self.items) - 1, int(index)))
        self._save_error = None
        if self._shown and self.items[index][0] != self.items[self.index][0]:
            self._save_video(self.items[self.index][0])  # on failure: message in the status line, navigation goes on
        self.index = index
        self._shown = True
        work = self._current()
        missing = [n for i, n in enumerate(KEYPOINTS) if np.isnan(work.xy[i]).any()]
        self.selected = missing[0] if missing else KEYPOINTS[0]
        self._refresh_frame()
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
        self._set_point(name, x, y)
        self.selected = self._next_after(name)
        self._refresh()

    def _on_moved(self, name: str, x: float, y: float) -> None:
        self._set_point(name, x, y)
        self._refresh()

    def _set_point(self, name: str, x: float, y: float) -> None:
        work = self._current()
        work.xy[KEYPOINTS.index(name)] = (x, y)
        work.hidden.discard(name)
        work.edited = True

    def mark_not_visible(self) -> None:
        if self.selected is None:
            return
        work = self._current()
        work.xy[KEYPOINTS.index(self.selected)] = np.nan
        work.hidden.add(self.selected)
        work.edited = True
        self.selected = self._next_after(self.selected)
        self._refresh()

    def swap_eyes(self) -> None:
        work = self._current()
        work.xy[[0, 1]] = work.xy[[1, 0]]
        if (KEYPOINTS[0] in work.hidden) != (KEYPOINTS[1] in work.hidden):
            work.hidden ^= {KEYPOINTS[0], KEYPOINTS[1]}
        work.edited = True
        self._refresh()

    def accept_frame(self) -> None:
        """Marks the shown frame labeled as it is (pre-filled points included); nothing to accept on an empty frame."""
        work = self._current()
        if np.isfinite(work.xy).any():
            work.edited = True

    def toggle_original(self) -> None:
        self.showing_original = not self.showing_original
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
        merged = dict(self._saved_labels(video))
        merged.update(edited)
        try:
            self.project.save_labels(video, merged)
        except Exception as exc:  # noqa: BLE001 - shown in the status line; edits stay in memory for the next save
            self._save_error = f"Could not save labels: {exc}"
            return False
        self._saved[video] = merged
        for i, w in self._work.items():
            if self.items[i][0] == video:
                w.edited = False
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
