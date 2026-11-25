"""Auto-adjust: suggest an adjustment recipe for a video from the model's confidence."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from fintrack.core.predictor import Predictor
    from fintrack.core.recipe import AdjustmentRecipe
    from fintrack.core.video import VideoSource


def auto_adjust(
    video: VideoSource,
    predictor: Predictor,
    n_frames: int = 5,
    seed: int | None = None,
    background: np.ndarray | None = None,
) -> AdjustmentRecipe:
    raise NotImplementedError("implemented by ticket #8")
