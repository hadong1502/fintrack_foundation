"""Test doubles shared across the suite."""

from __future__ import annotations

from typing import Callable

import numpy as np

from fintrack.core.keypoints import KEYPOINTS
from fintrack.core.types import Pose, Prediction, ScoreMaps

_N = len(KEYPOINTS)
_STRIDE = 8.0


class FakePredictor:
    """A Predictor stand-in that records its calls and needs no model.

    The default pose puts every keypoint at (frame.mean(), frame.shape[0]) + offset with likelihood 0.5.
    When scoremaps are asked for they decode exactly to that pose (global decode and tail-chain search).
    """

    def __init__(self, poses: Callable[[np.ndarray], Pose] | None = None):
        self._poses = poses
        self.calls: list[tuple[list[np.ndarray], bool, tuple[float, float]]] = []

    def _default_pose(self, frame: np.ndarray, offset: tuple[float, float]) -> Pose:
        xy = np.tile(np.array([float(frame.mean()), float(frame.shape[0])]) + np.asarray(offset, float), (_N, 1))
        return Pose(xy=xy, likelihood=np.full(_N, 0.5))

    def predict(self, frames, return_scoremaps: bool = False, offset: tuple[float, float] = (0.0, 0.0)):
        self.calls.append((list(frames), return_scoremaps, offset))
        out = []
        for frame in frames:
            pose = self._poses(frame) if self._poses is not None else self._default_pose(frame, offset)
            scoremaps = None
            if return_scoremaps:
                heatmaps = np.zeros((_N, 4, 4))
                heatmaps[:, 0, 0] = 0.5
                locref = np.zeros((_N, 4, 4, 2))
                locref[:, 0, 0] = pose.xy - np.asarray(offset, float) - _STRIDE / 2
                scoremaps = ScoreMaps(heatmaps=heatmaps, stride=_STRIDE, locref=locref, offset=offset)
            out.append(Prediction(pose, scoremaps))
        return out
