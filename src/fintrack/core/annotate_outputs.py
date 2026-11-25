"""DeepLabCut-format pose tables and the optional outputs of an annotation run (labeled video, quality report)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from fintrack.core.keypoints import KEYPOINT_COLORS, KEYPOINTS, SKELETON

if TYPE_CHECKING:
    import pandas

    from fintrack.core.types import CancelToken, PoseTrack
    from fintrack.core.video import VideoSource

QUALITY_FRAMES: int = 20
THUMBNAIL_WIDTH: int = 320


class Cancelled(Exception):
    """Raised by an output writer when its CancelToken is set."""


def pose_table(track: PoseTrack, scorer: str) -> pandas.DataFrame:
    """DLC single-animal layout: columns (scorer, bodyparts, coords), index = frame number."""
    import pandas as pd

    columns = pd.MultiIndex.from_product(
        [[scorer], list(KEYPOINTS), ["x", "y", "likelihood"]], names=["scorer", "bodyparts", "coords"]
    )
    data = np.concatenate([np.asarray(track.xy, float), np.asarray(track.likelihood, float)[..., None]], axis=2)
    return pd.DataFrame(data.reshape(len(track.frames), -1), index=np.asarray(track.frames), columns=columns)


def _draw_pose(img: np.ndarray, xy: np.ndarray, flagged: np.ndarray) -> None:
    """Draw dots (hollow when flagged) and white skeleton lines on a BGR image, in place. NaN points are skipped."""
    import cv2

    h, w = img.shape[:2]
    radius = max(2, round(min(h, w) / 160))
    pts = {}
    for k, name in enumerate(KEYPOINTS):
        x, y = xy[k]
        if np.isfinite(x) and np.isfinite(y):
            pts[name] = (int(round(x)), int(round(y)))
    for a, b in SKELETON:
        if a in pts and b in pts:
            cv2.line(img, pts[a], pts[b], (255, 255, 255), 1, cv2.LINE_AA)
    for k, name in enumerate(KEYPOINTS):
        if name in pts:
            r, g, b = KEYPOINT_COLORS[name]  # RGB -> BGR for OpenCV
            cv2.circle(img, pts[name], radius, (b, g, r), 1 if flagged[k] else -1, cv2.LINE_AA)


def _bgr(frame: np.ndarray) -> np.ndarray:
    """A writable 3-channel BGR copy of a frame (frames come as grayscale)."""
    import cv2

    if frame.ndim == 2:
        return cv2.cvtColor(np.asarray(frame, dtype=np.uint8), cv2.COLOR_GRAY2BGR)
    return np.array(frame, dtype=np.uint8)


def write_labeled_video(
    video: VideoSource,
    track: PoseTrack,
    flags: np.ndarray,
    path: Path,
    progress: Callable[[float], None] | None = None,
    cancel: CancelToken | None = None,
) -> None:
    """Original frames with the pose drawn, as a 3-channel mp4v video at `path`. Raises Cancelled on cancel."""
    import cv2

    total = min(video.n_frames, len(track.frames))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), video.fps or 30.0, (video.width, video.height))
    if not writer.isOpened():
        raise OSError(f"Cannot write labeled video: {path}")
    try:
        for i in range(total):
            if cancel is not None and cancel.cancelled:
                raise Cancelled
            img = _bgr(video.frame(i))
            _draw_pose(img, track.xy[i], flags[i])
            writer.write(img)
            if progress is not None:
                progress((i + 1) / total)
    finally:
        writer.release()


def frames_to_check(track: PoseTrack, flags: np.ndarray, n: int = 20) -> list[int]:
    """Frame numbers worth a look: most flagged points first, then lowest mean likelihood, then frame number."""
    xy = np.asarray(track.xy, float)
    lik = np.asarray(track.likelihood, float)
    flags = np.asarray(flags, bool)
    n_flagged = flags.sum(axis=1)
    missing = np.isnan(xy).any(axis=2).any(axis=1)
    all_nan = np.isnan(lik).all(axis=1)
    mean_lik = np.where(all_nan, 0.0, np.nanmean(np.where(all_nan[:, None], 0.0, lik), axis=1))
    rows = [i for i in range(len(track.frames)) if n_flagged[i] > 0 or missing[i]]
    rows.sort(key=lambda i: (-int(n_flagged[i]), float(mean_lik[i]), int(track.frames[i])))
    return [int(track.frames[i]) for i in rows[:n]]


def write_quality_report(video: VideoSource, track: PoseTrack, flags: np.ndarray, path: Path, title: str) -> None:
    """One self-contained HTML file: summary, per-keypoint table, and thumbnails of the frames to check."""
    import base64
    from html import escape

    import cv2

    xy = np.asarray(track.xy, float)
    lik = np.asarray(track.likelihood, float)
    flags = np.asarray(flags, bool)
    n_frames = len(track.frames)
    row_of = {int(f): i for i, f in enumerate(track.frames)}
    rows = []
    for k, name in enumerate(KEYPOINTS):
        col = lik[:, k]
        mean = f"{np.nanmean(col):.3f}" if np.isfinite(col).any() else "n/a"
        flagged = 100.0 * flags[:, k].mean() if n_frames else 0.0
        missing = 100.0 * np.isnan(xy[:, k]).any(axis=1).mean() if n_frames else 0.0
        rows.append(f"<tr><td>{escape(name)}</td><td>{mean}</td><td>{flagged:.1f}</td><td>{missing:.1f}</td></tr>")
    cards = []
    for f in frames_to_check(track, flags, QUALITY_FRAMES):
        i = row_of[f]
        img = _bgr(video.frame(i))
        _draw_pose(img, xy[i], flags[i])
        height = max(1, round(img.shape[0] * THUMBNAIL_WIDTH / img.shape[1]))
        thumb = cv2.resize(img, (THUMBNAIL_WIDTH, height), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            continue
        uri = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
        names = [KEYPOINTS[k] for k in range(len(KEYPOINTS)) if flags[i, k] or np.isnan(xy[i, k]).any()]
        cards.append(
            f'<figure><img src="{uri}" alt="frame {f}" width="{THUMBNAIL_WIDTH}">'
            f"<figcaption>Frame {f}: {escape(', '.join(names)) or 'none'}</figcaption></figure>"
        )
    body = "\n".join(cards) if cards else "<p>No frames need checking.</p>"
    table_rows = "\n".join(rows)
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{escape(title)}</title>
<style>body{{font-family:sans-serif;margin:2em}}td,th{{padding:2px 10px;text-align:right}}
td:first-child,th:first-child{{text-align:left}}figure{{display:inline-block;margin:8px;vertical-align:top}}</style>
</head><body>
<h1>{escape(title)}</h1>
<p>Video: {escape(str(video.path))} ({video.width}x{video.height}, {video.n_frames} frames, {video.fps:g} fps)</p>
<h2>Keypoints</h2>
<table><tr><th>Keypoint</th><th>Mean likelihood</th><th>% flagged</th><th>% missing</th></tr>
{table_rows}
</table>
<h2>Frames to check (up to {QUALITY_FRAMES})</h2>
{body}
</body></html>
"""
    Path(path).write_text(html, encoding="utf-8")
