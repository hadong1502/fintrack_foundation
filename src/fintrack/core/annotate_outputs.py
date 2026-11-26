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


def flags_table(track: PoseTrack, flags: np.ndarray) -> pandas.DataFrame:
    """The flags file: index = frame number (as in pose_table), one 0/1 column per keypoint in KEYPOINTS order."""
    import pandas as pd

    data = np.asarray(flags, bool).astype(np.int8)
    index = pd.Index(np.asarray(track.frames), name="frame")
    return pd.DataFrame(data, index=index, columns=list(KEYPOINTS))


def _draw_pose(
    img: np.ndarray, xy: np.ndarray, flagged: np.ndarray, radius: int | None = None, ring_radius: int | None = None
) -> None:
    """Draw dots (rings when flagged) and white skeleton lines on a BGR image, in place. NaN points are skipped."""
    import cv2

    h, w = img.shape[:2]
    if radius is None:
        radius = max(2, round(min(h, w) / 160))
    ring = radius if ring_radius is None else ring_radius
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
            cv2.circle(img, pts[name], ring if flagged[k] else radius, (b, g, r), 2 if flagged[k] else -1, cv2.LINE_AA)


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
            try:
                img = _bgr(video.frame(i))
            except Exception:  # noqa: BLE001  (unreadable frame: a black frame keeps the frame count)
                img = np.zeros((video.height, video.width, 3), dtype=np.uint8)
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


MIN_CROP = 64  # px, smallest side of a thumbnail crop
CROP_MARGIN = 0.25  # of the keypoint box, added on every side


def _crop_box(xy: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) around the visible keypoints: their box plus a margin, at least MIN_CROP, inside the frame."""
    ok = np.isfinite(xy).all(axis=1)
    if not ok.any():
        return 0, 0, width, height
    pts = xy[ok]

    def span(lo: float, hi: float, size: int) -> tuple[int, int]:
        pad = (hi - lo) * CROP_MARGIN
        lo, hi = lo - pad, hi + pad
        if hi - lo < MIN_CROP:
            mid = (lo + hi) / 2
            lo, hi = mid - MIN_CROP / 2, mid + MIN_CROP / 2
        length = min(hi - lo, size)
        lo = min(max(lo, 0.0), size - length)  # slide inside the frame instead of shrinking
        return int(np.floor(lo)), int(min(size, np.ceil(lo + length)))

    x0, x1 = span(float(pts[:, 0].min()), float(pts[:, 0].max()), width)
    y0, y1 = span(float(pts[:, 1].min()), float(pts[:, 1].max()), height)
    return x0, y0, x1, y1


def _thumbnail(img: np.ndarray, xy: np.ndarray, flagged: np.ndarray) -> np.ndarray:
    """Crop around the fish, scale to THUMBNAIL_WIDTH, then draw the pose (dots radius 4, flagged rings radius 6)."""
    import cv2

    x0, y0, x1, y1 = _crop_box(xy, img.shape[1], img.shape[0])
    crop = img[y0:y1, x0:x1]
    scale = THUMBNAIL_WIDTH / crop.shape[1]
    height = max(1, round(crop.shape[0] * scale))
    thumb = cv2.resize(crop, (THUMBNAIL_WIDTH, height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    thumb = np.ascontiguousarray(thumb)
    _draw_pose(thumb, (xy - np.array([x0, y0], float)) * scale, flagged, radius=4, ring_radius=6)
    return thumb


def write_quality_report(
    video: VideoSource, track: PoseTrack, flags: np.ndarray, path: Path, title: str, *, filters=None
) -> None:
    """One self-contained HTML file: summary, per-keypoint table, legend and thumbnails of the frames to check.

    `filters` (a FilterSettings) is listed in the report when given.
    """
    import base64
    from html import escape

    import cv2

    from fintrack.core.annotate import GAP_FILLED_LIKELIHOOD

    xy = np.asarray(track.xy, float)
    lik = np.asarray(track.likelihood, float)
    flags = np.asarray(flags, bool)
    n_frames = len(track.frames)
    row_of = {int(f): i for i, f in enumerate(track.frames)}
    filled = flags & (lik == GAP_FILLED_LIKELIHOOD)  # gap-filled points carry a made-up likelihood
    rows = []
    for k, name in enumerate(KEYPOINTS):
        col = np.where(filled[:, k], np.nan, lik[:, k])
        mean = f"{np.nanmean(col):.3f}" if np.isfinite(col).any() else "n/a"
        flagged = 100.0 * flags[:, k].mean() if n_frames else 0.0
        missing = 100.0 * np.isnan(xy[:, k]).any(axis=1).mean() if n_frames else 0.0
        pct_filled = 100.0 * filled[:, k].mean() if n_frames else 0.0
        rows.append(
            f"<tr><td>{escape(name)}</td><td>{mean}</td><td>{flagged:.1f}</td><td>{missing:.1f}</td><td>{pct_filled:.1f}</td></tr>"
        )
    cards = []
    for f in frames_to_check(track, flags, QUALITY_FRAMES):
        i = row_of[f]
        try:
            img = _bgr(video.frame(i))
        except Exception:  # noqa: BLE001  (unreadable frame: no thumbnail)
            continue
        thumb = _thumbnail(img, xy[i], flags[i])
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
    if filters is None:
        filter_text = "not recorded"
    else:
        cutoff = "off" if filters.likelihood_cutoff is None else f"{filters.likelihood_cutoff:g} ({filters.cutoff_action})"
        speed = "off" if filters.max_speed is None else f"{filters.max_speed:g} px/frame"
        gap = "off" if filters.max_speed is None or filters.max_gap <= 0 else f"{filters.max_gap} frames"
        filter_text = f"likelihood cut-off: {cutoff}; speed limit: {speed}; gap fill: {gap}"
    legend = f"""<h2>Legend</h2>
<ul>
<li>Filled dot: the point was kept.</li>
<li>Ring: the point is flagged.</li>
<li>No dot: the point is missing (removed by a filter, or not visible).</li>
</ul>
<p><b>Flagged</b>: a filter rejected the point (likelihood below the cut-off, a jump faster than the speed limit) or filled it by interpolation.
<b>Missing</b>: the point has no position. <b>% filled</b>: points filled by gap fill; their likelihood ({GAP_FILLED_LIKELIHOOD:g}) is not real, so they are left out of the mean likelihood.</p>
<p>Filter settings used: {escape(filter_text)}.</p>
<p>Frame numbers start at 0.</p>"""
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{escape(title)}</title>
<style>body{{font-family:sans-serif;margin:2em}}td,th{{padding:2px 10px;text-align:right}}
td:first-child,th:first-child{{text-align:left}}figure{{display:inline-block;margin:8px;vertical-align:top}}</style>
</head><body>
<h1>{escape(title)}</h1>
<p>Video: {escape(str(video.path))} ({video.width}x{video.height}, {video.n_frames} frames, {video.fps:g} fps)</p>
<h2>Keypoints</h2>
<table><tr><th>Keypoint</th><th>Mean likelihood</th><th>% flagged</th><th>% missing</th><th>% filled</th></tr>
{table_rows}
</table>
{legend}
<h2>Frames to check (up to {QUALITY_FRAMES})</h2>
{body}
</body></html>
"""
    Path(path).write_text(html, encoding="utf-8")
