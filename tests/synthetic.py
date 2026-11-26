"""Synthetic videos for tests: tiny uniform-grey movies and tif stacks, written into a temp folder."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import tifffile


def _write_movie(path, n, size, fps, color, codec) -> Path:
    # Always write 3-channel frames with isColor=True; `color` is kept for the signature only. The
    # grey frames are B=G=R, which is also what VideoCapture hands back for a grey file. OpenCV
    # 4.11's ffmpeg writer with isColor=False (gray8 input) intermittently raises "Unknown C++
    # exception from OpenCV code" on the first frame write: about 6% of fresh processes (9/150)
    # hit it, then every writer in that process fails for a while. isColor=True: 0/150. See
    # .claude/agent-reports/2026-11-24_t3-cv2-writer-flake.md.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (width, height), True)
    if not writer.isOpened():
        raise RuntimeError(f"cannot write {codec} video to {path}")
    for i in range(n):
        writer.write(np.full((height, width, 3), 10 * i, np.uint8))
    writer.release()
    return path


def write_avi(path, n=20, size=(64, 48), fps=30.0, color=False, codec="FFV1") -> Path:
    """Frame i is uniform grey level 10*i (B=G=R=10*i when `color`). `size` is (width, height)."""
    return _write_movie(path, n, size, fps, color, codec)


def write_mp4(path, n=20, size=(64, 48), fps=30.0) -> Path:
    """Same content as write_avi, lossy mp4v codec."""
    return _write_movie(path, n, size, fps, True, "mp4v")


def write_tif(path, n=20, size=(64, 48), dtype="uint8", rgb=False) -> Path:
    """One page per frame. uint8: frame i is uniform 10*i; uint16: 1000*i. `rgb` writes (n, H, W, 3), R=G=B."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = size
    step = {"uint8": 10, "uint16": 1000}[dtype]
    levels = (np.arange(n) * step).astype(dtype)
    stack = np.broadcast_to(levels[:, None, None], (n, height, width)).copy()
    if rgb:
        stack = np.repeat(stack[..., None], 3, axis=-1)
        tifffile.imwrite(str(path), stack, photometric="rgb")
    else:
        tifffile.imwrite(str(path), stack, photometric="minisblack")
    return path


def write_avi_frames(path, frames, fps=30.0) -> Path:
    """Write the given uint8 (H, W) frames as a lossless FFV1 avi (3-channel, B=G=R; never isColor=False)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), fps, (width, height), True)
    if not writer.isOpened():
        raise RuntimeError(f"cannot write FFV1 video to {path}")
    for frame in frames:
        writer.write(np.repeat(np.asarray(frame, np.uint8)[:, :, None], 3, axis=2))
    writer.release()
    return path
