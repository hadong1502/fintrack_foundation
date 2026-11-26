"""Demo panel on the Annotate tab: model picker, Demo run toggle and status (ticket #6)."""

from __future__ import annotations

from typing import Callable

import numpy as np
from PySide6.QtWidgets import QApplication, QComboBox, QLabel, QPushButton, QVBoxLayout, QWidget

from fintrack.core import (
    DeviceInfo,
    FilterSettings,
    ModelInfo,
    ModelLibrary,
    Predictor,
    VideoError,
    auto_adjust,
    crop_offset,
    demo_frames,
    demo_result,
)
from fintrack.ui.pose_overlay import PoseOverlay

AUTO_FRAMES = 3  # random frames per Auto-adjust run: 6 recipes x 3 frames = 18 predicted frames
LOADING_MSG = "Loading model…"
NO_MODEL_MSG = "No model available: import or select one in the Models tab."


class _Responsive:
    """Predictor wrapper that lets the UI process events before every predict call (one per recipe)."""

    def __init__(self, predictor: Predictor):
        self._predictor = predictor

    def predict(self, *args, **kwargs):
        QApplication.processEvents()
        return self._predictor.predict(*args, **kwargs)


def suggest_recipe(workspace, predictor: Predictor):
    """Auto-adjust the workspace's current video starting from the recipe shown in its panel: the crop, CLAHE, invert
    and motion view are kept, brightness/contrast/gamma are chosen (the UI processes events between predict calls)."""
    base = workspace.recipe_panel.recipe()
    background = workspace.project.background(workspace.videos.current_id()) if base.motion_view else None
    return auto_adjust(
        workspace.current_source(), _Responsive(predictor), n_frames=AUTO_FRAMES, background=background, base=base
    )


class DemoPanel(QWidget):
    """Runs the model on the current frame and draws the result; nothing is written to disk."""

    tail_chain: bool = True  # set by the filter panel (#7)
    filters: FilterSettings | None = None

    def __init__(
        self,
        workspace,
        library: ModelLibrary | None,
        device: DeviceInfo | None = None,
        predictor_factory: Callable[[ModelInfo, str | None], Predictor] = Predictor,
        parent=None,
    ):
        super().__init__(parent)
        self.workspace = workspace
        if getattr(workspace, "demo_panel", None) is None:
            workspace.demo_panel = self  # the workspace keeps the panel (and its predictors) alive and releases them
        self.library = library
        self.device = device
        self._factory = predictor_factory
        self._busy = False
        self._predictors: dict[tuple[str, str | None], Predictor] = {}
        self.overlay = PoseOverlay(workspace.player.view.overlay_scene)

        self.model_box = QComboBox(self)
        self.demo_button = QPushButton("Demo run", self)
        self.status_label = QLabel("", self)
        self.status_label.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(self.model_box)
        layout.addWidget(self.demo_button)
        layout.addWidget(self.status_label)

        self.demo_button.clicked.connect(self.run_demo)
        workspace.recipe_panel.auto_button.clicked.connect(self.run_auto)
        self.model_box.currentIndexChanged.connect(self.clear)
        workspace.player.frameChanged.connect(self.clear)
        workspace.videos.currentVideoChanged.connect(self.clear)
        workspace.recipe_panel.recipeChanged.connect(self.clear)
        self.refresh_models()

    def set_filters(self, tail_chain: bool, filters: FilterSettings | None) -> None:
        self.tail_chain = tail_chain
        self.filters = filters
        self.clear()

    def refresh_models(self) -> None:
        """Reload the model names, keeping the selection when it still exists (else the default)."""
        keep = self.model_box.currentText()
        names = [m.name for m in self.library.list()] if self.library is not None else []
        default = self.library.default() if self.library is not None else None
        self.model_box.blockSignals(True)
        self.model_box.clear()
        self.model_box.addItems(names)
        want = keep if keep in names else (default.name if default is not None else None)
        if want in names:
            self.model_box.setCurrentIndex(names.index(want))
        self.model_box.blockSignals(False)
        self.overlay.clear()
        for key in [k for k in self._predictors if k[0] not in names]:
            del self._predictors[key]
        self._update_state()

    def _update_state(self, *_args) -> None:
        ws = self.workspace
        video_id = ws.videos.current_id()
        if self.model_box.count() == 0:
            message = NO_MODEL_MSG
        elif ws.current_source() is None:
            message = "Select a video to run the demo."
            if video_id is not None:
                try:
                    entry = ws.project.video(video_id)
                except KeyError:
                    entry = None
                if entry is not None and entry.missing:
                    message = f"Video file is missing: {entry.path}"
        else:
            message = ""
        self.demo_button.setEnabled(not message and not self._busy)
        self.workspace.recipe_panel.auto_button.setEnabled(not message and not self._busy)
        if not self._busy:
            self.status_label.setText(message)

    def release(self) -> None:
        """Drop the cached predictors (called when the workspace shuts down)."""
        self._predictors.clear()

    def clear(self, *_args) -> None:
        self.overlay.clear()
        self._update_state()

    def _predictor(self, name: str) -> Predictor:
        device = None if self.device is None else self.device.device
        key = (name, device)
        if key not in self._predictors:
            self.status_label.setText(LOADING_MSG)
            QApplication.processEvents()
            self._predictors[key] = self._factory(self.library.get(name), device)
        return self._predictors[key]

    def run_demo(self) -> None:
        if self.overlay.visible:
            self.clear()
            return
        ws = self.workspace
        name = self.model_box.currentText()
        if ws.current_source() is None or not name:
            self._update_state()
            return
        self._busy = True  # processEvents during the model load must not start a second demo
        self.demo_button.setEnabled(False)
        try:
            self._run(name)
        finally:
            QApplication.processEvents()  # clicks queued while the UI was frozen are dropped: the button is disabled
            text = self.status_label.text()
            self._busy = False
            self._update_state()
            if text != LOADING_MSG:  # keep results and errors; only a stale "Loading model…" is recomputed
                self.status_label.setText(text)

    def _run(self, name: str) -> None:
        ws = self.workspace
        try:
            predictor = self._predictor(name)
        except Exception as exc:  # ModelError or any load failure: show it, never raise out of a slot
            self.status_label.setText(f"Could not load model {name!r}: {exc}")
            return
        source, video_id = ws.current_source(), ws.videos.current_id()  # re-read: events ran during the load
        if source is None or video_id is None or name != self.model_box.currentText():
            self._update_state()
            return
        recipe = ws.recipe_panel.recipe()
        frame = ws.player.current_frame
        try:
            background = ws.project.background(video_id) if recipe.motion_view else None
            filters = self.filters
            n = len(demo_frames(frame, source.n_frames)) if filters is not None and filters.max_speed is not None else 1
            self.status_label.setText(f"Running demo on {n} frame{'s' if n != 1 else ''}…")
            QApplication.processEvents()
            pose, flags = demo_result(
                source, frame, recipe, predictor,
                filters=self.filters, tail_chain=self.tail_chain, background=background,
            )
        except VideoError as exc:
            self.status_label.setText(str(exc))
            return
        except Exception as exc:
            self.status_label.setText(f"Demo failed: {exc}")
            return
        self.overlay.show(pose, origin=crop_offset(recipe), flagged=flags)
        like = pose.likelihood
        valid = np.asarray(like, dtype=float) if like is not None else np.array([])
        valid = valid[~np.isnan(valid)]
        mean_text = f"{float(np.mean(valid)):.2f}" if len(valid) else "n/a"
        n_flagged = int(np.count_nonzero(flags))
        text = f"Demo: frame {frame}, mean likelihood {mean_text}"
        if n_flagged > 0:
            text += f", {n_flagged} flagged"
        self.status_label.setText(text)

    def run_auto(self) -> None:
        """Auto-adjust the current video with the selected model and preview the result for accept or cancel."""
        ws = self.workspace
        name = self.model_box.currentText()
        if self._busy or ws.current_source() is None or not name:
            self._update_state()
            return
        self._busy = True
        self.demo_button.setEnabled(False)
        ws.recipe_panel.auto_button.setEnabled(False)
        try:
            self._auto(name)
        finally:
            text = self.status_label.text()
            self._busy = False
            self._update_state()
            if text != LOADING_MSG:
                self.status_label.setText(text)

    def _auto(self, name: str) -> None:
        ws = self.workspace
        try:
            predictor = self._predictor(name)
        except Exception as exc:
            self.status_label.setText(f"Could not load model {name!r}: {exc}")
            return
        source, video_id = ws.current_source(), ws.videos.current_id()
        if source is None or video_id is None or name != self.model_box.currentText():
            return
        self.status_label.setText("Auto-adjusting…")
        QApplication.processEvents()
        try:
            recipe = suggest_recipe(ws, predictor)
        except Exception as exc:
            self.status_label.setText(f"Auto-adjust failed: {exc}")
            return
        if ws.current_source() is not source or ws.videos.current_id() != video_id:
            self.status_label.setText("")  # the video changed during the run: drop the stale suggestion
            return
        ws.recipe_panel.preview_recipe(recipe)
        self.status_label.setText("Auto-adjust: previewing the best recipe. Accept or cancel.")
