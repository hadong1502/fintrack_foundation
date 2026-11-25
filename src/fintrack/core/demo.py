"""Demo run: the model's pose on one frame, with the same processing as an annotation run."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fintrack.core.filters import apply_filters
from fintrack.core.keypoints import KEYPOINTS
from fintrack.core.recipe import apply_recipe, crop_offset
from fintrack.core.tailchain import tail_chain_search
from fintrack.core.types import Pose, PoseTrack

if TYPE_CHECKING:
    from fintrack.core.filters import FilterSettings
    from fintrack.core.predictor import Predictor
    from fintrack.core.recipe import AdjustmentRecipe
    from fintrack.core.video import VideoSource

DEMO_WINDOW: int = 15  # frames on each side used by the time filters


def demo_frames(frame_index: int, n_frames: int, window: int = DEMO_WINDOW) -> range:
    """Frames the time filters see for a demo run: frame_index +- window, clipped to [0, n_frames)."""
    if not 0 <= frame_index < n_frames:
        raise IndexError(f"frame index {frame_index} out of range [0, {n_frames})")
    return range(max(0, frame_index - window), min(n_frames, frame_index + window + 1))


def _predict_poses(
    video: VideoSource,
    indices: list[int],
    recipe: AdjustmentRecipe,
    predictor: Predictor,
    tail_chain: bool,
    background: np.ndarray | None,
) -> list[Pose]:
    """Poses for the given frames from one predict call; kept in memory only."""
    adjusted = [apply_recipe(video.frame(i), recipe, background) for i in indices]
    predictions = predictor.predict(adjusted, return_scoremaps=tail_chain, offset=crop_offset(recipe))
    if tail_chain:
        return [tail_chain_search(p.scoremaps) for p in predictions]
    return [p.pose for p in predictions]


def demo_result(
    video: VideoSource,
    frame_index: int,
    recipe: AdjustmentRecipe,
    predictor: Predictor,
    filters: FilterSettings | None = None,
    tail_chain: bool = True,
    background: np.ndarray | None = None,
) -> tuple[Pose, np.ndarray]:
    """(pose, flags (12,) bool) for frame_index; demo_run(...) == demo_result(...)[0]."""
    n_points = len(KEYPOINTS)
    if filters is None:
        pose = _predict_poses(video, [frame_index], recipe, predictor, tail_chain, background)[0]
        return pose, np.zeros(n_points, dtype=bool)

    if filters.max_speed is None:
        frames = [frame_index]  # no time filter: the frame alone decides
    else:
        frames = list(demo_frames(frame_index, video.n_frames))
    poses = _predict_poses(video, frames, recipe, predictor, tail_chain, background)
    track = PoseTrack(
        frames=np.asarray(frames, dtype=int),
        xy=np.stack([p.xy for p in poses]),
        likelihood=np.stack([p.likelihood for p in poses]),
    )
    result = apply_filters(track, filters)
    k = frames.index(frame_index)
    pose = Pose(xy=result.track.xy[k], likelihood=result.track.likelihood[k])
    return pose, np.asarray(result.flags[k], dtype=bool)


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
    return demo_result(video, frame_index, recipe, predictor, filters, tail_chain, background)[0]
