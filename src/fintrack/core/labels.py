"""Label I/O in DeepLabCut CollectedData format, and label quality checks."""

from __future__ import annotations

import os
from collections.abc import Mapping

from fintrack.core.types import Pose, QCFlag

COLLECTED_DATA = "CollectedData_fintrack"  # file stem; .h5 + .csv
TAIL_LENGTH_RANGE = (1.8, 9.0)  # tail path length / head length outside -> "tail_length_outlier"
TAIL_SPACING_RANGE = (0.5, 2.0)  # tail1..tail9 segment / median segment outside -> "uneven_tail_spacing"


def eye_sides_swapped(pose: Pose) -> bool | None:
    """True when eye_left / eye_right are on the wrong sides; None when an eye or the swim bladder is not visible."""
    raise NotImplementedError("implemented by ticket #10")


def image_name(frame: int) -> str:
    """f"img{frame:06d}.png"."""
    raise NotImplementedError("implemented by ticket #10")


def frame_from_image_name(name: str) -> int:
    """Inverse of image_name."""
    raise NotImplementedError("implemented by ticket #10")


def read_collected_data(path: str | os.PathLike) -> dict[str, Pose]:
    """Image name -> pose, from a CollectedData .h5 or .csv."""
    raise NotImplementedError("implemented by ticket #10")


def write_collected_data(path: str | os.PathLike, poses: Mapping[str, Pose], scorer: str = "fintrack") -> None:
    """Writes .h5 and .csv side by side, DeepLabCut single-animal CollectedData format, KEYPOINTS order."""
    raise NotImplementedError("implemented by ticket #10")


def check_labels(poses: Mapping[str, Pose], frame_size: tuple[int, int]) -> dict[str, list[QCFlag]]:
    """QC flags per image; frame_size = (width, height); every key of `poses` is in the result."""
    raise NotImplementedError("implemented by ticket #10")
