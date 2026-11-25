"""Label I/O in DeepLabCut CollectedData format, and label quality checks."""

from __future__ import annotations

import os
from collections.abc import Mapping

from fintrack.core.types import Pose, QCFlag


def read_collected_data(path: str | os.PathLike) -> dict[str, Pose]:
    """Image name -> pose, from a CollectedData .h5 or .csv."""
    raise NotImplementedError("implemented by ticket #10")


def write_collected_data(path: str | os.PathLike, poses: Mapping[str, Pose], scorer: str = "fintrack") -> None:
    """Writes .h5 and .csv side by side, DeepLabCut single-animal CollectedData format, KEYPOINTS order."""
    raise NotImplementedError("implemented by ticket #10")


def check_labels(poses: Mapping[str, Pose], frame_size: tuple[int, int]) -> dict[str, list[QCFlag]]:
    """QC flags per image; frame_size = (width, height); every key of `poses` is in the result."""
    raise NotImplementedError("implemented by ticket #10")
