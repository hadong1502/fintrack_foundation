"""Frame selection panel on the Fine-tune tab: Add frame, Auto-select, the frame list and Remove (ticket #9)."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from fintrack.core import ModelInfo, Predictor, auto_select
from fintrack.ui.labeling_window import LabelingWindow
from fintrack.ui.review_grid import ReviewGrid
from fintrack.ui.status import SAVE_ERRORS, show_status

DEFAULT_FRAMES_PER_VIDEO = 20
_FRAME_ROLE = Qt.ItemDataRole.UserRole


class FrameSelectionPanel(QWidget):
    """Edits `Project.frame_selection` of the current video; marks (manual/auto) are stored in the project."""

    def __init__(
        self,
        workspace,
        library=None,
        device=None,
        parent=None,
        *,
        predictor_factory: Callable[[ModelInfo, str | None], Predictor] = Predictor,
    ):
        super().__init__(parent)
        self.predictor_factory = predictor_factory
        self.labeling_window = None
        self.review_grid = None
        self.workspace = workspace
        self.library = library
        self.device = device
        self._predictors: dict[tuple[str, str | None], Predictor] = {}
        self._auto_busy = False  # an Auto-adjust run is in progress
        self.add_button = QPushButton("Add frame", self)
        self.auto_box = QSpinBox(self)
        self.auto_box.setRange(1, 1000)
        self.auto_box.setValue(DEFAULT_FRAMES_PER_VIDEO)
        self.auto_box.setSuffix(" frames per video")
        self.auto_button = QPushButton("Auto-select", self)
        self.list = QListWidget(self)
        self.list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.remove_button = QPushButton("Remove selected", self)
        self.label_button = QPushButton("Label frames", self)
        self.review_button = QPushButton("Review labels", self)
        self.review_button.setEnabled(False)
        self.status_label = QLabel("", self)
        self.status_label.setWordWrap(True)

        row = QHBoxLayout()
        row.addWidget(self.auto_box)
        row.addWidget(self.auto_button)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Frame selection", self))
        layout.addWidget(self.add_button)
        layout.addLayout(row)
        layout.addWidget(self.list)
        layout.addWidget(self.remove_button)
        layout.addWidget(self.label_button)
        layout.addWidget(self.review_button)
        layout.addWidget(self.status_label)

        self.add_button.clicked.connect(self.add_current_frame)
        self.auto_button.clicked.connect(self.run_auto_select)
        self.remove_button.clicked.connect(self.remove_selected)
        self.label_button.clicked.connect(self.open_labeling)
        self.review_button.clicked.connect(self.open_review)
        # this tab has no demo panel: the recipe panel's Auto-adjust uses this panel's predictor cache (story 39)
        workspace.recipe_panel.auto_button.clicked.connect(self.run_auto_adjust)
        workspace.sourceChanged.connect(self.refresh)
        self.refresh()

    def _video_id(self) -> str | None:
        video_id = self.workspace.videos.current_id()
        return video_id if video_id is not None and self.workspace.current_source() is not None else None

    def refresh(self, *_args) -> None:
        self.list.clear()
        video_id = self._video_id()
        if video_id is not None:
            for frame, mark in self.workspace.project.frame_marks(video_id).items():
                item = QListWidgetItem(f"Frame {frame} - {mark}")
                item.setData(_FRAME_ROLE, frame)
                self.list.addItem(item)
        enabled = video_id is not None
        for w in (self.add_button, self.auto_button, self.auto_box, self.remove_button):
            w.setEnabled(enabled)
        self.label_button.setEnabled(bool(self._label_items()))
        self._update_auto_adjust()
        project = self.workspace.project
        self.review_button.setEnabled(any(project.labels(v.video_id) for v in project.videos()))

    def open_review(self) -> None:
        """Opens the label review grid (top-level; kept in `review_grid`), or raises the one that is open."""
        grid = self.review_grid
        if grid is not None and grid.isVisible():
            grid.raise_()
            grid.activateWindow()
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.status_label.setText("Loading labels...")
            QApplication.processEvents()
            self.review_grid = ReviewGrid(self.workspace.project)
            self.status_label.setText("")
        except Exception as exc:  # noqa: BLE001 - never let an exception escape the click
            self.status_label.setText(f"Could not open the review grid: {exc}")
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.review_grid.closed.connect(self._labels_may_have_changed)
        self.review_grid.show()

    def _label_items(self) -> list[tuple[str, int]]:
        project = self.workspace.project
        return [(v.video_id, f) for v in project.videos() for f in sorted(project.frame_selection(v.video_id))]

    def add_current_frame(self) -> None:
        video_id = self._video_id()
        if video_id is None:
            return
        try:
            self.workspace.project.add_frames(video_id, [self.workspace.player.current_frame], "manual")
        except SAVE_ERRORS as exc:
            self._save_failed(exc)
        self.refresh()

    def remove_selected(self) -> None:
        video_id = self._video_id()
        if video_id is None:
            return
        drop = {int(i.data(_FRAME_ROLE)) for i in self.list.selectedItems()}
        if not drop:
            return
        project = self.workspace.project
        try:
            project.set_frame_selection(video_id, [f for f in project.frame_selection(video_id) if f not in drop])
        except SAVE_ERRORS as exc:
            self._save_failed(exc)
            return
        self.refresh()

    def _save_failed(self, exc: Exception) -> None:
        message = f"Could not save the frame selection: {exc}"
        self.status_label.setText(message)
        show_status(self, message)

    def open_labeling(self) -> None:
        """Opens the labeling window over every selected frame. Saves nothing itself. An open window is closed first
        (which saves its edits) and replaced; if it refuses to close (save failed, user said No) it is raised instead."""
        window = self.labeling_window
        if window is not None and window.isVisible() and not window.close():
            window.raise_()
            window.activateWindow()
            return
        items, skipped = self._openable_items()
        if not items:
            self.status_label.setText("; ".join(skipped) or "No frames selected to label.")
            return
        predictor, message = None, None
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.status_label.setText("Loading model...")
            QApplication.processEvents()
            try:
                predictor = self._predictor()
                if predictor is None:
                    message = "no model in the library"
            except Exception as exc:  # noqa: BLE001 - the window still opens, without pre-fill
                message = str(exc) or type(exc).__name__
            try:
                # top-level on purpose (no Qt parent): the window must outlive a rebuilt panel and is closed by release()
                self.labeling_window = LabelingWindow(
                    self.workspace.project, items, predictor, model_message=message
                )
            except Exception as exc:  # noqa: BLE001 - never let an exception escape the click
                skipped.append(f"Could not open the labeling window: {exc}")
                self.status_label.setText("; ".join(skipped))
                return
            self.status_label.setText("; ".join(skipped))
        finally:
            QApplication.restoreOverrideCursor()
        self.labeling_window.labelsSaved.connect(self._labels_may_have_changed)
        self.labeling_window.closed.connect(self._labels_may_have_changed)
        self.labeling_window.show()

    def _labels_may_have_changed(self, *_args) -> None:
        """The labeling window saved or closed, or the review grid closed: Label/Review buttons follow the labels."""
        try:
            self.refresh()
        except RuntimeError:  # this panel was deleted (rebuilt workspace) while the window stayed open
            pass

    def _openable_items(self) -> tuple[list[tuple[str, int]], list[str]]:
        """The (video, frame) items whose video opens, and a 'Skipped <video>: <reason>' line for each that does not."""
        project = self.workspace.project
        items, skipped, bad = [], [], set()
        for video, frame in self._label_items():
            if video in bad:
                continue
            if not any(v == video for v, _ in items):
                try:
                    project.open_video(video).close()
                except Exception as exc:  # noqa: BLE001 - missing file, unreadable video ...
                    bad.add(video)
                    skipped.append(f"Skipped {video}: {exc}")
                    continue
            items.append((video, frame))
        return items, skipped

    def release(self) -> None:
        window = self.labeling_window
        if window is not None and window.isVisible():
            window.close()  # saves its edits; if that fails and the user says No it stays open on its own
        grid = self.review_grid
        if grid is not None and grid.isVisible():
            grid.close()  # saves its decisions
        self._predictors.clear()

    def _predictor(self) -> Predictor | None:
        """The default model's predictor, or None (variety only) when there is no library or no model."""
        if self.library is None:
            return None
        info = self.library.default()
        if info is None:
            return None
        device = None if self.device is None else self.device.device
        key = (info.name, device)
        if key not in self._predictors:
            self._predictors[key] = self.predictor_factory(info, device)
        return self._predictors[key]

    def _update_auto_adjust(self) -> None:
        """Auto-adjust needs a shown video and a default model in the library."""
        if getattr(self.workspace, "demo_panel", None) is not None:
            return  # a demo panel owns the button on that workspace
        has_model = self.library is not None and self.library.default() is not None
        self.workspace.recipe_panel.auto_button.setEnabled(
            self._video_id() is not None and has_model and not self._auto_busy
        )

    def run_auto_adjust(self) -> None:
        """Auto-adjust the current video with the default model and preview the result for Accept or Cancel."""
        from fintrack.ui.demo_panel import suggest_recipe

        ws = self.workspace
        video_id, source = self._video_id(), ws.current_source()
        if self._auto_busy or video_id is None or getattr(ws, "demo_panel", None) is not None:
            return
        self._auto_busy = True
        self._update_auto_adjust()
        try:
            self.status_label.setText("Loading model...")
            QApplication.processEvents()
            try:
                predictor = self._predictor()
            except Exception as exc:  # noqa: BLE001 - never raise out of the click
                self.status_label.setText(f"Could not load the model: {exc}")
                return
            if predictor is None:
                self.status_label.setText("No model available: import or select one in the Models tab.")
                return
            if ws.current_source() is not source or self._video_id() != video_id:
                self.status_label.setText("")  # the video changed while the model loaded
                return
            self.status_label.setText("Auto-adjusting...")
            QApplication.processEvents()
            try:
                recipe = suggest_recipe(ws, predictor)
            except Exception as exc:  # noqa: BLE001
                self.status_label.setText(f"Auto-adjust failed: {exc}")
                return
            if ws.current_source() is not source or self._video_id() != video_id:
                self.status_label.setText("")  # the video changed during the run: drop the stale suggestion
                return
            ws.recipe_panel.preview_recipe(recipe)
            self.status_label.setText("Auto-adjust: previewing the best recipe. Accept or cancel.")
        finally:
            self._auto_busy = False
            self._update_auto_adjust()

    def _auto_select_videos(self) -> list[str]:
        """The ticked videos, in list order; the current video when none is ticked."""
        ticked = self.workspace.videos.ticked_ids()
        if ticked:
            return list(ticked)
        current = self._video_id()
        return [] if current is None else [current]

    def run_auto_select(self) -> None:
        """Auto-select N frames per video over the ticked videos (the current video when none is ticked); each video's
        frames go to its own selection. A video that cannot be read is skipped with a message."""
        ws = self.workspace
        videos = self._auto_select_videos()
        if self._video_id() is None or not videos:
            return
        project = ws.project
        current = self._video_id()
        self.auto_button.setEnabled(False)
        self.status_label.setText("Selecting frames…")
        QApplication.processEvents()
        note = ""
        added: list[tuple[str, int]] = []
        problems: list[str] = []
        try:
            try:
                predictor = self._predictor()
            except Exception as exc:  # the model could not load: fall back to variety only
                predictor, note = None, f" (model unavailable, by variety only: {exc})"
            for k, video_id in enumerate(videos, 1):
                self.status_label.setText(f"Selecting frames: {video_id} ({k}/{len(videos)})…")
                QApplication.processEvents()
                try:
                    chosen = self._auto_select_one(video_id, predictor, video_id == current)
                    project.add_frames(video_id, chosen, "auto")
                except Exception as exc:  # noqa: BLE001 - missing or unreadable video, a save error ...
                    problems.append(f"Skipped {video_id}: {exc}")
                    continue
                added.append((video_id, len(chosen)))
            how = "by uncertainty and variety" if predictor is not None else "by variety"
            if not added:
                text = "No frames added."
            elif len(videos) == 1:
                text = f"Added {added[0][1]} frames {how}{note}."
            else:
                text = f"Added frames {how}{note}: " + ", ".join(f"{n} to {v}" for v, n in added) + "."
            self.status_label.setText(" ".join([text, *problems]))
        except Exception as exc:  # noqa: BLE001 - never raise out of the click
            self.status_label.setText(f"Auto-select failed: {exc}")
        finally:
            self.refresh()

    def _auto_select_one(self, video_id: str, predictor, is_current: bool) -> list[int]:
        """auto_select on one video (seeded: the same video gives the same proposals), with the recipe shown for the
        current video and the saved recipe for the others."""
        project = self.workspace.project
        recipe = self.workspace.recipe_panel.recipe() if is_current else project.recipe(video_id)
        background = project.background(video_id) if recipe.motion_view else None
        source = self.workspace.current_source() if is_current else project.open_video(video_id)
        try:
            return auto_select(
                {video_id: source},
                {video_id: recipe},
                self.auto_box.value(),
                predictor,
                exclude={video_id: project.frame_selection(video_id)},
                selected={video_id: project.frame_selection(video_id)},
                seed=0,
                backgrounds={video_id: background} if background is not None else None,
            )[video_id]
        finally:
            if not is_current:
                source.close()
