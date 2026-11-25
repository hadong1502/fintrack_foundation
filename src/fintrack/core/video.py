"""Video source: lazy, cached frame access to avi/mp4/mov files and tif stacks."""

from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import tifffile

from .errors import VideoError

VIDEO_EXTENSIONS: tuple[str, ...] = (".avi", ".mp4", ".mov", ".tif", ".tiff")


_TIF_EXTENSIONS = (".tif", ".tiff")
_RANGE_SAMPLE_PAGES = 10


class _CvReader:
    """Movie files through cv2.VideoCapture; reads sequentially when it can, seeks otherwise."""

    def __init__(self, path: Path):
        self._path = path
        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            self._cap.release()
            raise VideoError(f"Cannot open video: {path}")
        self.n_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._last_read = -1

    def read(self, index: int) -> np.ndarray:
        if index != self._last_read + 1:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, img = self._cap.read()
        if not ok:
            self._last_read = -2  # decoder position unknown: force a seek next time
            raise VideoError(f"Cannot read frame {index} of {self._path}")
        self._last_read = index
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

    def close(self) -> None:
        self._cap.release()


class _TifReader:
    """Tif stacks through tifffile, one page per frame, read on demand."""

    def __init__(self, path: Path):
        self._path = path
        try:
            self._tif = tifffile.TiffFile(str(path))
            self.n_frames = len(self._tif.pages)
            first = self._tif.pages[0].asarray()
        except Exception as exc:
            raise VideoError(f"Cannot open video: {path} ({exc})") from exc
        self.height, self.width = first.shape[:2]
        interval = (self._tif.imagej_metadata or {}).get("finterval")
        self.fps = 1.0 / interval if interval else 0.0
        self._lo = self._hi = 0.0
        if first.dtype != np.uint8:
            pages = np.linspace(0, self.n_frames - 1, min(_RANGE_SAMPLE_PAGES, self.n_frames)).astype(int)
            samples = [first if i == 0 else self._page(int(i)) for i in pages]
            self._lo = float(min(s.min() for s in samples))
            self._hi = float(max(s.max() for s in samples))
            if self._hi <= self._lo:
                self._hi = self._lo + 1.0

    def _page(self, index: int) -> np.ndarray:
        return self._tif.pages[index].asarray()

    def read(self, index: int) -> np.ndarray:
        try:
            img = self._page(index)
        except Exception as exc:
            raise VideoError(f"Cannot read frame {index} of {self._path} ({exc})") from exc
        if img.dtype != np.uint8:
            scaled = (img.astype(np.float32) - self._lo) / (self._hi - self._lo) * 255.0
            img = np.clip(scaled, 0, 255).round().astype(np.uint8)
        if img.ndim == 3:
            img = cv2.cvtColor(np.ascontiguousarray(img[..., :3]), cv2.COLOR_RGB2GRAY)
        return img

    def close(self) -> None:
        self._tif.close()


class VideoSource:
    """One open video. Frames are grayscale uint8 (H, W), read lazily through a small LRU cache."""

    path: Path
    n_frames: int
    fps: float  # tif stacks: 0.0 unless known
    width: int
    height: int

    def __init__(self, path: str | os.PathLike, cache_size: int = 64):
        """Raises VideoError if the file cannot be opened."""
        if cache_size < 0:
            raise ValueError("cache_size must be >= 0")
        self.path = Path(path)
        if self.path.suffix.lower() not in VIDEO_EXTENSIONS:
            raise VideoError(f"Unsupported video type: {self.path}")
        if not self.path.is_file():
            raise VideoError(f"Video file not found: {self.path}")
        if self.path.suffix.lower() in _TIF_EXTENSIONS:
            self._reader = _TifReader(self.path)
        else:
            self._reader = _CvReader(self.path)
        if self._reader.n_frames <= 0:
            self._reader.close()
            raise VideoError(f"Video has no frames: {self.path}")
        self.n_frames = self._reader.n_frames
        self.fps = self._reader.fps
        self.width = self._reader.width
        self.height = self._reader.height
        self._cache_size = cache_size
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._closed = False

    def frame(self, index: int) -> np.ndarray:
        """Frame `index` as uint8 (H, W); IndexError out of range."""
        if self._closed:
            raise VideoError(f"Video is closed: {self.path}")
        if not isinstance(index, (int, np.integer)) or not 0 <= index < self.n_frames:
            raise IndexError(f"Frame index {index!r} out of range [0, {self.n_frames})")
        index = int(index)
        cached = self._cache.get(index)
        if cached is not None:
            self._cache.move_to_end(index)
            return cached
        img = np.ascontiguousarray(self._reader.read(index), dtype=np.uint8)
        img.flags.writeable = False
        if self._cache_size:
            self._cache[index] = img
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return img

    @property
    def cached_frames(self) -> int:
        """Number of frames now held in the cache."""
        return len(self._cache)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._cache.clear()
            self._reader.close()

    def __enter__(self) -> VideoSource:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def open_video(path: str | os.PathLike, cache_size: int = 64) -> VideoSource:
    return VideoSource(path, cache_size=cache_size)
