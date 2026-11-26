"""Shared value types that cross the core boundary.

Coordinates are original video pixels (x right, y down, origin at the top-left pixel corner, the DeepLabCut
convention). Keypoints that are not visible are NaN. Arrays are indexed in KEYPOINTS order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from fintrack.core.keypoints import KEYPOINTS


@dataclass(frozen=True)
class Pose:
    """One fish's keypoints in one frame."""

    xy: np.ndarray  # (12, 2) float, NaN = not visible
    likelihood: np.ndarray | None = None  # (12,) float in [0, 1]; None for human labels

    @property
    def visible(self) -> np.ndarray:
        """(12,) bool: True where the keypoint has a position."""
        return ~np.isnan(self.xy).any(axis=1)

    @classmethod
    def empty(cls) -> Pose:
        """A pose with no visible keypoint and no likelihood."""
        return cls(xy=np.full((len(KEYPOINTS), 2), np.nan))


@dataclass(frozen=True)
class PoseTrack:
    """A pose sequence over frames of one video."""

    frames: np.ndarray  # (T,) int frame numbers, increasing
    xy: np.ndarray  # (T, 12, 2) float, NaN = missing
    likelihood: np.ndarray  # (T, 12) float, NaN = missing


@dataclass(frozen=True)
class ModelInfo:
    """Metadata of a model package."""

    name: str
    path: Path  # package folder
    keypoints: tuple[str, ...]
    parent: str | None = None
    created: str = ""  # ISO 8601
    training_data: str = ""  # human-readable description
    settings: dict = field(default_factory=dict)
    heldout_error_px: float | None = None
    is_base: bool = False


@dataclass(frozen=True)
class QCFlag:
    """A quality-control warning about one label."""

    code: str  # "eyes_swapped" | "outside_frame" | "uneven_tail_spacing" | "tail_length_outlier"
    keypoint: str | None
    message: str


@dataclass(frozen=True)
class ScoreMaps:
    """Per-keypoint score maps of one frame, as the model outputs them."""

    heatmaps: np.ndarray  # (12, h, w) float in [0, 1]
    stride: float  # pixels of the model input per heatmap cell
    locref: np.ndarray | None = None  # (12, h, w, 2) offsets in input pixels, or None
    offset: tuple[float, float] = (0.0, 0.0)  # (x, y) of the model input's origin in original pixels (crop)


@dataclass(frozen=True)
class Prediction:
    """The model's output for one frame."""

    pose: Pose  # likelihood always set
    scoremaps: ScoreMaps | None = None


class CancelToken:
    """A flag a long-running call checks to stop early."""

    def __init__(self) -> None:
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    @property
    def cancelled(self) -> bool:
        return self._cancelled


@dataclass(frozen=True)
class Progress:
    """Progress report of a long-running call."""

    fraction: float  # 0..1
    message: str = ""
    loss: float | None = None


ProgressCallback = Callable[[Progress], None]
