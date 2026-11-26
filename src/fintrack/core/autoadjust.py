"""Auto-adjust: suggest an adjustment recipe for a video from the model's confidence."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from fintrack.core.recipe import AdjustmentRecipe, apply_recipe

if TYPE_CHECKING:
    from fintrack.core.predictor import Predictor
    from fintrack.core.video import VideoSource

# The grid is the readable range: every candidate is a mild single-knob change, so no result can clip the
# frame or flatten its texture. The identity comes first and wins ties, so a model that does not care keeps
# the frame as it is. Six recipes x 5 frames = 30 predicted frames (the UI uses 3 frames = 18), which keeps a 1280x960 video
# to roughly 10 s on the GPU at 0.4 s/frame.
AUTO_GRID: tuple[AdjustmentRecipe, ...] = (
    AdjustmentRecipe(),
    AdjustmentRecipe(brightness=30.0),
    AdjustmentRecipe(brightness=-30.0),
    AdjustmentRecipe(gamma=0.7),
    AdjustmentRecipe(gamma=1.4),
    AdjustmentRecipe(contrast=1.5),
)


def auto_adjust(
    video: VideoSource,
    predictor: Predictor,
    n_frames: int = 5,
    seed: int | None = None,
    background: np.ndarray | None = None,
    base: AdjustmentRecipe | None = None,
) -> AdjustmentRecipe:
    """`base` (the video's current recipe; identity if None) with the brightness, contrast and gamma of the AUTO_GRID
    entry that gives the highest mean likelihood over `n_frames` random frames of `video`.

    The crop, CLAHE, invert and motion view of `base` are kept, and every candidate is scored on the frames as the
    model sees them with those settings (cropped). `background` is needed only when `base` has motion view on.
    One predict call per candidate (frames batched). Writes nothing.
    """
    base = base if base is not None else AdjustmentRecipe()
    candidates = [
        replace(base, brightness=g.brightness, contrast=g.contrast, gamma=g.gamma) for g in AUTO_GRID
    ]
    n = video.n_frames
    k = max(1, min(n_frames, n))
    indices = sorted(int(i) for i in np.random.default_rng(seed).choice(n, size=k, replace=False))
    frames = [video.frame(i) for i in indices]
    best, best_score = candidates[0], -np.inf
    for recipe in candidates:
        adjusted = [apply_recipe(f, recipe, background) for f in frames]
        predictions = predictor.predict(adjusted)
        score = float(np.mean([np.nanmean(p.pose.likelihood) for p in predictions]))
        if np.isnan(score):
            continue
        if score > best_score:
            best, best_score = recipe, score
    return best
