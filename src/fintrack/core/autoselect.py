"""Auto-select: choose frames to label, half by model uncertainty and half by k-means variety."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from fintrack.core.predictor import Predictor
    from fintrack.core.recipe import AdjustmentRecipe
    from fintrack.core.video import VideoSource


def auto_select(
    videos: Mapping[str, VideoSource],
    recipes: Mapping[str, AdjustmentRecipe],
    n_per_video: int,
    predictor: Predictor | None = None,
    min_spacing: int = 10,
    exclude: Mapping[str, Collection[int]] | None = None,
    seed: int | None = None,
    backgrounds: Mapping[str, np.ndarray] | None = None,
) -> dict[str, list[int]]:
    """video_id -> chosen frames. All by variety when predictor is None."""
    raise NotImplementedError("implemented by ticket #9")
