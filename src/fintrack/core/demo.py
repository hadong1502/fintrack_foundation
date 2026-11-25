"""Demo run: the model's pose on one frame, with the same processing as an annotation run."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from fintrack.core.filters import FilterSettings
    from fintrack.core.predictor import Predictor
    from fintrack.core.recipe import AdjustmentRecipe
    from fintrack.core.types import Pose
    from fintrack.core.video import VideoSource

DEMO_WINDOW: int = 15  # frames on each side used by the time filters


def demo_run(
    video: VideoSource,
    frame_index: int,
    recipe: AdjustmentRecipe,
    predictor: Predictor,
    filters: FilterSettings | None = None,
    tail_chain: bool = True,
    background: np.ndarray | None = None,
) -> Pose:
    """Pose for frame_index only; time filters use frames within +-DEMO_WINDOW; writes nothing to disk."""
    raise NotImplementedError("implemented by ticket #6")
