"""Video source: lazy, cached frame access to avi/mp4/mov files and tif stacks."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

VIDEO_EXTENSIONS: tuple[str, ...] = (".avi", ".mp4", ".mov", ".tif", ".tiff")


class VideoSource:
    """One open video. Frames are grayscale uint8 (H, W), read lazily through a small LRU cache."""

    path: Path
    n_frames: int
    fps: float  # tif stacks: 0.0 unless known
    width: int
    height: int

    def __init__(self, path: str | os.PathLike, cache_size: int = 64):
        """Raises VideoError if the file cannot be opened."""
        raise NotImplementedError("implemented by ticket #3")

    def frame(self, index: int) -> np.ndarray:
        """Frame `index` as uint8 (H, W); IndexError out of range."""
        raise NotImplementedError("implemented by ticket #3")

    @property
    def cached_frames(self) -> int:
        """Number of frames now held in the cache."""
        raise NotImplementedError("implemented by ticket #3")

    def close(self) -> None:
        raise NotImplementedError("implemented by ticket #3")

    def __enter__(self) -> VideoSource:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def open_video(path: str | os.PathLike, cache_size: int = 64) -> VideoSource:
    return VideoSource(path, cache_size=cache_size)
