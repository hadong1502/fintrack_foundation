"""Recipe panel: sliders and checkboxes that edit the selected video's adjustment recipe live (ticket #4)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import fields, replace

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from fintrack.core import AdjustmentRecipe, Project
from fintrack.ui.status import SAVE_ERRORS, show_status

_MAX_PIXELS = 100_000


class RecipePanel(QWidget):
    """Edits the recipe of the current video; every change is saved to the project and announced."""

    recipeChanged = Signal(object)  # AdjustmentRecipe, emitted after every control change

    def __init__(self, project: Project, parent=None):
        super().__init__(parent)
        self._project = project
        self._video_id: str | None = None

        self.brightness_slider = self._slider(-100, 100, 0)
        self.contrast_slider = self._slider(20, 500, 100)
        self.gamma_slider = self._slider(20, 500, 100)
        self.clahe_slider = self._slider(0, 100, 0)
        self.invert_box = QCheckBox("Invert")
        self.motion_box = QCheckBox("Motion view")
        self.crop_box = QCheckBox("Crop")
        self.crop_x = self._spin(0)
        self.crop_y = self._spin(0)
        self.crop_w = self._spin(1)
        self.crop_h = self._spin(1)
        self.reset_button = QPushButton("Reset")
        self.apply_ticked_button = QPushButton("Apply to ticked videos")
        # Auto-adjust (ticket #8): the model-dependent run lives in DemoPanel, which owns the predictors and
        # enables auto_button; accept/cancel are enabled only while a suggestion is being previewed.
        self.auto_button = QPushButton("Auto-adjust")
        self.auto_accept_button = QPushButton("Accept")
        self.auto_cancel_button = QPushButton("Cancel")
        self._preview: AdjustmentRecipe | None = None
        self._baseline = AdjustmentRecipe()  # what the controls showed before the user's latest change

        form = QFormLayout()
        self._value_labels: list[tuple[QSlider, QLabel, float]] = []
        for text, slider, scale in (
            ("Brightness", self.brightness_slider, 1),
            ("Contrast", self.contrast_slider, 100),
            ("Gamma", self.gamma_slider, 100),
            ("Local contrast", self.clahe_slider, 10),
        ):
            label = QLabel()
            label.setMinimumWidth(36)
            self._value_labels.append((slider, label, scale))
            row = QHBoxLayout()
            row.addWidget(slider, 1)
            row.addWidget(label)
            form.addRow(text, row)

        crop_row = QHBoxLayout()
        for name, spin in (("x", self.crop_x), ("y", self.crop_y), ("w", self.crop_w), ("h", self.crop_h)):
            crop_row.addWidget(QLabel(name))
            crop_row.addWidget(spin)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.invert_box)
        layout.addWidget(self.motion_box)
        layout.addWidget(self.crop_box)
        layout.addLayout(crop_row)
        layout.addWidget(self.reset_button)
        layout.addWidget(self.apply_ticked_button)
        auto_row = QHBoxLayout()
        for w in (self.auto_button, self.auto_accept_button, self.auto_cancel_button):
            auto_row.addWidget(w)
        layout.addLayout(auto_row)

        for slider in (self.brightness_slider, self.contrast_slider, self.gamma_slider, self.clahe_slider):
            slider.valueChanged.connect(self._on_control_changed)
        for box in (self.invert_box, self.motion_box, self.crop_box):
            box.toggled.connect(self._on_control_changed)
        for spin in (self.crop_x, self.crop_y, self.crop_w, self.crop_h):
            spin.valueChanged.connect(self._on_control_changed)
        self.reset_button.clicked.connect(lambda: self.set_recipe(AdjustmentRecipe()))
        self.auto_accept_button.clicked.connect(self.accept_preview)
        self.auto_cancel_button.clicked.connect(self.cancel_preview)
        self.auto_button.setEnabled(False)
        self._update_preview_buttons()

        self._update_value_labels()
        self.set_video(None)

    @staticmethod
    def _slider(low: int, high: int, value: int) -> QSlider:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(low, high)
        slider.setValue(value)
        return slider

    @staticmethod
    def _spin(minimum: int) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(minimum, _MAX_PIXELS)
        spin.setValue(minimum)
        return spin

    def _controls(self) -> list[QWidget]:
        return [
            self.brightness_slider, self.contrast_slider, self.gamma_slider, self.clahe_slider,
            self.invert_box, self.motion_box, self.crop_box,
            self.crop_x, self.crop_y, self.crop_w, self.crop_h,
            self.reset_button, self.apply_ticked_button,
        ]  # fmt: skip

    def _update_value_labels(self) -> None:
        for slider, label, scale in self._value_labels:
            label.setText(f"{slider.value() / scale:g}")

    def _load(self, recipe: AdjustmentRecipe) -> None:
        """Put `recipe` into the controls without saving or emitting."""
        blockers = [QSignalBlocker(w) for w in self._controls()]
        self.brightness_slider.setValue(round(recipe.brightness))
        self.contrast_slider.setValue(round(recipe.contrast * 100))
        self.gamma_slider.setValue(round(recipe.gamma * 100))
        self.clahe_slider.setValue(round(recipe.clahe * 10))
        self.invert_box.setChecked(recipe.invert)
        self.motion_box.setChecked(recipe.motion_view)
        self.crop_box.setChecked(recipe.crop is not None)
        if recipe.crop is not None:
            x, y, w, h = recipe.crop
            self.crop_x.setValue(x)
            self.crop_y.setValue(y)
            self.crop_w.setValue(w)
            self.crop_h.setValue(h)
        del blockers
        self._update_value_labels()

    def set_video(self, video_id: str | None) -> None:
        """Load project.recipe(id) into the controls; None disables them."""
        self._video_id = video_id
        self._preview = None
        self._update_preview_buttons()
        for w in self._controls():
            w.setEnabled(video_id is not None)
        if video_id is None:
            return
        recipe = self._project.recipe(video_id)
        self._load(recipe)
        self._baseline = self.recipe()
        if recipe.crop is None:  # offer the full frame as the starting crop
            entry = self._project.video(video_id)
            blockers = [QSignalBlocker(w) for w in (self.crop_x, self.crop_y, self.crop_w, self.crop_h)]
            self.crop_x.setValue(0)
            self.crop_y.setValue(0)
            self.crop_w.setValue(max(entry.width, 1))
            self.crop_h.setValue(max(entry.height, 1))
            del blockers

    def recipe(self) -> AdjustmentRecipe:
        crop = None
        if self.crop_box.isChecked():
            crop = (self.crop_x.value(), self.crop_y.value(), self.crop_w.value(), self.crop_h.value())
        return AdjustmentRecipe(
            brightness=float(self.brightness_slider.value()),
            contrast=self.contrast_slider.value() / 100,
            gamma=self.gamma_slider.value() / 100,
            clahe=self.clahe_slider.value() / 10,
            invert=self.invert_box.isChecked(),
            motion_view=self.motion_box.isChecked(),
            crop=crop,
        )

    def set_recipe(self, recipe: AdjustmentRecipe) -> None:
        """Update the controls, save the whole recipe for the current video, emit recipeChanged."""
        self._load(recipe)
        self._on_control_changed(whole=True)

    def reload(self) -> None:
        """Show the project's recipe for the current video again (another panel may have changed it); emits
        recipeChanged when the shown recipe changes. Does nothing while a suggestion is previewed."""
        if self._video_id is None or self._preview is not None:
            return
        try:
            recipe = self._project.recipe(self._video_id)
        except KeyError:  # the video was removed elsewhere; the workspace handles that
            return
        before = self.recipe()
        self._load(recipe)
        self._baseline = self.recipe()
        if self._baseline != before:
            self.recipeChanged.emit(self._baseline)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.reload()  # its tab is shown again: the other tab may have changed this video's recipe

    def _update_preview_buttons(self) -> None:
        on = self._preview is not None
        self.auto_accept_button.setEnabled(on)
        self.auto_cancel_button.setEnabled(on)

    def preview_recipe(self, recipe: AdjustmentRecipe) -> None:
        """Show `recipe` in the controls and announce it, without saving it to the project, until accepted or cancelled."""
        if self._video_id is None:
            return
        self._load(recipe)
        self._preview = recipe
        self._update_preview_buttons()
        self.recipeChanged.emit(self.recipe())

    def accept_preview(self) -> None:
        if self._preview is not None:
            self._preview = None
            self._update_preview_buttons()
            self._on_control_changed()  # saves the shown recipe

    def cancel_preview(self) -> None:
        """Back to the project's recipe for this video."""
        if self._preview is None:
            return
        self._preview = None
        self._update_preview_buttons()
        if self._video_id is not None:
            self._load(self._project.recipe(self._video_id))
            self._baseline = self.recipe()
        self.recipeChanged.emit(self.recipe())

    def _on_control_changed(self, *_args, whole: bool = False) -> None:
        """Save the change for the current video: only the fields that differ from what the controls showed before,
        written onto the project's current recipe (another tab may have saved other fields); `whole` saves all."""
        if self._preview is not None:  # an edit during a preview keeps the edited recipe
            self._preview = None
            self._update_preview_buttons()
        self._update_value_labels()
        recipe = self.recipe()
        if self._video_id is not None:
            try:
                current = self._project.recipe(self._video_id)
                if not whole:
                    changed = {
                        f.name: getattr(recipe, f.name)
                        for f in fields(AdjustmentRecipe)
                        if getattr(recipe, f.name) != getattr(self._baseline, f.name)
                    }
                    recipe = replace(current, **changed)
                if recipe != current:
                    self._project.set_recipe([self._video_id], recipe)
            except SAVE_ERRORS as exc:  # shown; the controls keep the new value
                show_status(self, f"Could not save the recipe: {exc}")
            if recipe != self.recipe():
                self._load(recipe)  # fields saved from the other tab show here too
                recipe = self.recipe()
        self._baseline = recipe
        self.recipeChanged.emit(recipe)

    def apply_to(self, video_ids: Iterable[str]) -> None:
        """project.set_recipe(ids, self.recipe()); a save error is shown in the status bar."""
        try:
            self._project.set_recipe(video_ids, self.recipe())
        except SAVE_ERRORS as exc:
            show_status(self, f"Could not save the recipe: {exc}")
