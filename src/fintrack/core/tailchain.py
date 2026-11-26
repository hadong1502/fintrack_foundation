"""Tail-chain search: place each tail keypoint at the best score within a radius of the previous one."""

from __future__ import annotations

import numpy as np

from fintrack.core.types import Pose, ScoreMaps

SEGMENT_PER_HEAD: float = 0.6  # tail segment length estimate as a fraction of head length
TAIL1_RADIUS_FACTOR: float = 2.0  # swim bladder -> tail1 search radius multiplier
MIN_RADIUS_CELLS: float = 2.0  # smallest search radius, in heatmap cells


def _clean(scoremaps: ScoreMaps) -> ScoreMaps:
    """Copy with NaN heatmap cells and NaN locref entries set to 0, so corrupt values never win or poison a position."""
    locref = scoremaps.locref
    if locref is not None:
        locref = np.nan_to_num(np.asarray(locref, dtype=float), nan=0.0)
    hm = np.nan_to_num(np.asarray(scoremaps.heatmaps, dtype=float), nan=0.0)
    return ScoreMaps(heatmaps=hm, stride=scoremaps.stride, locref=locref, offset=scoremaps.offset)


def _positions(scoremaps: ScoreMaps) -> np.ndarray:
    """Refined pixel position of every cell, before the crop offset: (12, h, w, 2) as (x, y)."""
    hm = np.asarray(scoremaps.heatmaps)
    _, h, w = hm.shape
    stride = float(scoremaps.stride)
    pos = np.empty((hm.shape[0], h, w, 2), dtype=float)
    pos[..., 0] = (np.arange(w) * stride + 0.5 * stride)[None, None, :]
    pos[..., 1] = (np.arange(h) * stride + 0.5 * stride)[None, :, None]
    if scoremaps.locref is not None:
        pos += np.asarray(scoremaps.locref, dtype=float)
    return pos


def _finish(scoremaps: ScoreMaps, xy: np.ndarray, likelihood: np.ndarray) -> Pose:
    offset = np.asarray(scoremaps.offset, dtype=float)
    return Pose(xy=np.nan_to_num(xy + offset), likelihood=likelihood)


def global_decode(scoremaps: ScoreMaps) -> Pose:
    """Place each keypoint at the argmax of its own score map."""
    scoremaps = _clean(scoremaps)
    hm = np.asarray(scoremaps.heatmaps, dtype=float)
    pos = _positions(scoremaps)
    n = hm.shape[0]
    flat = np.argmax(hm.reshape(n, -1), axis=1)
    idx = np.arange(n)
    xy = pos.reshape(n, -1, 2)[idx, flat]
    return _finish(scoremaps, xy, hm.reshape(n, -1)[idx, flat])


def tail_chain_search(scoremaps: ScoreMaps, radius_segments: float = 1.75) -> Pose:
    """Eyes and swim bladder at their global best; each tail point is the best score within a radius of the previous."""
    scoremaps = _clean(scoremaps)
    hm = np.asarray(scoremaps.heatmaps, dtype=float)
    pos = _positions(scoremaps)
    n = hm.shape[0]
    flat_hm = hm.reshape(n, -1)
    flat_pos = pos.reshape(n, -1, 2)
    xy = np.zeros((n, 2))
    lik = np.zeros(n)
    for k in range(3):
        j = int(np.argmax(flat_hm[k]))
        xy[k], lik[k] = flat_pos[k, j], flat_hm[k, j]

    head_length = float(np.linalg.norm((xy[0] + xy[1]) / 2 - xy[2]))
    radius = max(radius_segments * SEGMENT_PER_HEAD * head_length, MIN_RADIUS_CELLS * float(scoremaps.stride))
    prev = xy[2]
    for k in range(3, n):
        r = TAIL1_RADIUS_FACTOR * radius if k == 3 else radius
        dist = np.linalg.norm(flat_pos[k] - prev, axis=1)
        inside = dist <= r
        if inside.any():
            j = int(np.argmax(np.where(inside, flat_hm[k], -np.inf)))
        else:
            j = int(np.argmin(dist))
        xy[k], lik[k] = flat_pos[k, j], flat_hm[k, j]
        prev = xy[k]
    return _finish(scoremaps, xy, lik)
