"""Recipe panel: sliders and checkboxes that edit the selected video's adjustment recipe live (ticket #4)."""

from __future__ import annotations

from collections.abc import Iterable

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QPushButton, QSlider, QSpinBox, QWidget

from fintrack.core import AdjustmentRecipe, Project


class RecipePanel(QWidget):
    recipeChanged = Signal(object)  # AdjustmentRecipe, emitted after every control change

    # controls (attribute names fixed for tests): brightness_slider, contrast_slider, gamma_slider, clahe_slider
    # (QSlider); invert_box, motion_box, crop_box (QCheckBox); crop_x, crop_y, crop_w, crop_h (QSpinBox);
    # reset_button, apply_ticked_button (QPushButton).
    brightness_slider: QSlider
    contrast_slider: QSlider
    gamma_slider: QSlider
    clahe_slider: QSlider
    invert_box: QCheckBox
    motion_box: QCheckBox
    crop_box: QCheckBox
    crop_x: QSpinBox
    crop_y: QSpinBox
    crop_w: QSpinBox
    crop_h: QSpinBox
    reset_button: QPushButton
    apply_ticked_button: QPushButton

    def __init__(self, project: Project, parent=None):
        raise NotImplementedError("implemented by ticket #4")

    def set_video(self, video_id: str | None) -> None:
        """Load project.recipe(id) into the controls; None disables them."""
        raise NotImplementedError("implemented by ticket #4")

    def recipe(self) -> AdjustmentRecipe:
        raise NotImplementedError("implemented by ticket #4")

    def set_recipe(self, recipe: AdjustmentRecipe) -> None:
        """Update the controls, save for the current video, emit recipeChanged."""
        raise NotImplementedError("implemented by ticket #4")

    def apply_to(self, video_ids: Iterable[str]) -> None:
        """project.set_recipe(ids, self.recipe())."""
        raise NotImplementedError("implemented by ticket #4")
