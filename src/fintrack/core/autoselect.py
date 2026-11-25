"""Auto-select: choose frames to label, half by model uncertainty and half by k-means variety."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING

import cv2
import numpy as np

from fintrack.core.keypoints import TAIL_KEYPOINTS
from fintrack.core.recipe import apply_recipe, crop_offset
from fintrack.core.tailchain import tail_chain_search

if TYPE_CHECKING:
    from fintrack.core.predictor import Predictor
    from fintrack.core.recipe import AdjustmentRecipe
    from fintrack.core.video import VideoSource

MAX_POOL: int = 300  # frames scored per video; longer videos are sampled evenly
PREDICT_CHUNK: int = 16  # frames per Predictor.predict call, so a long video never holds every tensor at once
FEATURE_SIZE: tuple[int, int] = (24, 16)  # downsampled frame (width, height) used for the variety clustering
IMPLAUSIBLE_WEIGHT: float = 0.5  # weight of the tail-segment implausibility next to (1 - mean likelihood)
SEGMENT_RATIO_LIMIT: float = 4.0  # a tail segment this many times the median one counts as fully implausible
_N_TAIL = len(TAIL_KEYPOINTS)


def _uncertainty(prediction) -> float:
    """Higher = the model is less sure: low likelihood, or tail segments of very uneven length."""
    like = np.asarray(prediction.pose.likelihood, dtype=float)
    score = 1.0 - float(np.mean(like)) if len(like) else 1.0
    if prediction.scoremaps is not None:
        tail = tail_chain_search(prediction.scoremaps).xy[-_N_TAIL:]
        seg = np.linalg.norm(np.diff(tail, axis=0), axis=1)
        median = float(np.median(seg))
        if median > 1e-6:
            ratio = float(seg.max()) / median
            score += IMPLAUSIBLE_WEIGHT * min(1.0, max(0.0, (ratio - 1.0) / (SEGMENT_RATIO_LIMIT - 1.0)))
    return score


def _kmeans(x: np.ndarray, k: int, rng: np.random.Generator, n_init: int = 5, iters: int = 50) -> np.ndarray:
    """Centroids of the best of `n_init` k-means++ runs (lowest inertia)."""
    best, best_inertia = None, np.inf
    for _ in range(n_init):
        centers = [x[rng.integers(len(x))]]
        d2 = ((x - centers[0]) ** 2).sum(1)
        for _ in range(1, k):
            total = d2.sum()
            nxt = rng.choice(len(x), p=d2 / total) if total > 0 else rng.integers(len(x))
            centers.append(x[nxt])
            d2 = np.minimum(d2, ((x - x[nxt]) ** 2).sum(1))
        c = np.array(centers)
        for _ in range(iters):
            dist = ((x[:, None, :] - c[None]) ** 2).sum(2)
            label = dist.argmin(1)
            new = np.array([x[label == j].mean(0) if (label == j).any() else c[j] for j in range(k)])
            if np.allclose(new, c):
                break
            c = new
        inertia = ((x[:, None, :] - c[None]) ** 2).sum(2).min(1).sum()
        if inertia < best_inertia:
            best, best_inertia = c, inertia
    return best


def _free(frame: int, chosen: list[int], min_spacing: int) -> bool:
    return all(abs(frame - c) >= min_spacing for c in chosen)


def _score_video(video, recipe, n_pool, predictor, exclude, background):
    """(pool frame numbers, features, uncertainty or None) for one video."""
    excluded = {int(f) for f in exclude}
    candidates = np.array([i for i in range(video.n_frames) if i not in excluded], dtype=int)
    if len(candidates) > MAX_POOL:
        candidates = candidates[np.unique(np.round(np.linspace(0, len(candidates) - 1, MAX_POOL)).astype(int))]
    offset = crop_offset(recipe)
    feats, scores = [], []
    for s in range(0, len(candidates), PREDICT_CHUNK):
        chunk = [int(i) for i in candidates[s : s + PREDICT_CHUNK]]
        adjusted = [apply_recipe(video.frame(i), recipe, background) for i in chunk]
        for a in adjusted:
            small = cv2.resize(a, FEATURE_SIZE, interpolation=cv2.INTER_AREA)
            feats.append(small.astype(np.float32).ravel() / 255.0)
        if predictor is not None:  # one offset per predict call: all frames of one video share one recipe
            predictions = predictor.predict(adjusted, return_scoremaps=True, offset=offset)
            scores.extend(_uncertainty(p) for p in predictions)
    return candidates, np.array(feats), (np.array(scores) if predictor is not None else None)


def _choose(candidates, feats, scores, n, min_spacing, rng) -> list[int]:
    chosen: list[int] = []
    if scores is not None:
        for j in np.argsort(-scores, kind="stable"):
            if len(chosen) >= n // 2:
                break
            if _free(int(candidates[j]), chosen, min_spacing):
                chosen.append(int(candidates[j]))
    k = min(n - len(chosen), len(candidates))
    if k > 0:  # variety: the frame nearest each k-means centroid
        centers = _kmeans(feats, k, rng)
        order = {int(f): j for j, f in enumerate(candidates)}
        for c in centers:
            if len(chosen) >= n:
                break
            dist = ((feats - c) ** 2).sum(1)
            for j in np.argsort(dist, kind="stable"):
                if _free(int(candidates[j]), chosen, min_spacing):
                    chosen.append(int(candidates[j]))
                    break
        # fill any shortfall (spacing blocked a centroid's frames) with the frame farthest from those chosen
        while len(chosen) < n:
            free = [j for j, f in enumerate(candidates) if _free(int(f), chosen, min_spacing)]
            if not free:
                break
            idx = [order[c] for c in chosen]
            if idx:
                dmin = ((feats[free][:, None, :] - feats[idx][None]) ** 2).sum(2).min(1)
                pick = free[int(dmin.argmax())]
            else:
                pick = free[0]
            chosen.append(int(candidates[pick]))
    return sorted(chosen)


def auto_select(
    videos: Mapping[str, VideoSource],
    recipes: Mapping[str, AdjustmentRecipe],
    n_per_video: int,
    predictor: Predictor | None = None,
    min_spacing: int = 10,
    exclude: Mapping[str, Collection[int]] | None = None,
    seed: int | None = None,
    backgrounds: Mapping[str, np.ndarray] | None = None,
) -> dict[str, list[int]]:
    """video_id -> chosen frames. All by variety when predictor is None.

    With a predictor, half (n // 2) of each video's frames are the least certain ones (low mean likelihood, or uneven
    tail segments) and the rest are chosen by k-means on downsampled frames; if spacing leaves fewer uncertain frames,
    variety makes up the difference. Frames are at least `min_spacing` apart, never in `exclude[video_id]`, and fewer
    than n are returned when that many do not fit. At most MAX_POOL frames per video are scored.
    """
    rng = np.random.default_rng(seed)
    out: dict[str, list[int]] = {}
    for video_id, video in videos.items():
        candidates, feats, scores = _score_video(
            video,
            recipes[video_id],
            n_per_video,
            predictor,
            (exclude or {}).get(video_id, ()),
            (backgrounds or {}).get(video_id),
        )
        out[video_id] = _choose(candidates, feats, scores, n_per_video, min_spacing, rng) if len(candidates) else []
    return out
