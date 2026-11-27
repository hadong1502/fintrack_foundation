"""Builders for the evaluation acceptance tests of ticket #21 (spec #16): literal synthetic fish tracks and
variable sets. Coordinates are image pixels (y points down)."""

from __future__ import annotations

import math

import numpy as np

from fintrack.core import PoseTrack
from fintrack.core.kinematics import KEYPOINT_NAMES, Definition, VariableSet

FAMILY = "theta[i] = angle(v_inv, p_t[i] - p_sb) for i = 1..9"


def make_track(points: dict[str, np.ndarray], T: int) -> PoseTrack:
    """Keypoint name -> (T, 2) or (2,) coordinates; unnamed keypoints are NaN. Frames 0..T-1, likelihood 1.0."""
    xy = np.full((T, len(KEYPOINT_NAMES), 2), np.nan)
    for name, coords in points.items():
        xy[:, KEYPOINT_NAMES.index(name)] = np.asarray(coords, dtype=float)
    return PoseTrack(frames=np.arange(T), xy=xy, likelihood=np.ones((T, len(KEYPOINT_NAMES))))


def straight_fish(T: int = 5) -> PoseTrack:
    """Every frame: p_eyeL (95, 80), p_eyeR (105, 80), p_sb (100, 100), p_t[k] = (100, 100 + 10k)."""
    pts = {"p_eyeL": np.array([95.0, 80.0]), "p_eyeR": np.array([105.0, 80.0]), "p_sb": np.array([100.0, 100.0])}
    for k in range(1, 10):
        pts[f"p_t{k}"] = np.array([100.0, 100.0 + 10 * k])
    return make_track(pts, T)


def bent_fish(alpha_deg: float, at: int = 6, T: int = 5) -> PoseTrack:
    """As straight_fish for k < at; for k >= at, p_t[k] = p_t[at-1] + 10 (k-at+1) (sin a, cos a) in image coordinates,
    so the tail turns by alpha counter-clockwise on screen from segment `at` on."""
    a = math.radians(alpha_deg)
    pts = {"p_eyeL": np.array([95.0, 80.0]), "p_eyeR": np.array([105.0, 80.0]), "p_sb": np.array([100.0, 100.0])}
    for k in range(1, 10):
        if k < at:
            pts[f"p_t{k}"] = np.array([100.0, 100.0 + 10 * k])
        else:
            base = np.array([100.0, 100.0 + 10 * (at - 1)])
            pts[f"p_t{k}"] = base + 10 * (k - at + 1) * np.array([math.sin(a), math.cos(a)])
    return make_track(pts, T)


def vs(*rows: str) -> VariableSet:
    """The default definitions followed by one Definition per row."""
    return VariableSet(VariableSet.default().definitions + tuple(Definition(r) for r in rows))


def ramp_track(values) -> PoseTrack:
    """straight_fish(T=len(values)) with p_t6 y = 160 + values per frame (NaN allowed), so
    x = along(p_t6, v_inv) equals 60 + values."""
    values = np.asarray(values, dtype=float)
    tr = straight_fish(T=len(values))
    tr.xy[:, KEYPOINT_NAMES.index("p_t6"), 1] = 160.0 + values
    return tr


def rot_track(angles_deg) -> PoseTrack:
    """straight_fish whose p_t6 = p_sb + 50 (sin a, cos a) per frame (image coordinates), so
    a = angle(v_inv, p_t6 - p_sb) equals the given angles."""
    a = np.radians(np.asarray(angles_deg, dtype=float))
    tr = straight_fish(T=len(a))
    tr.xy[:, KEYPOINT_NAMES.index("p_t6")] = np.array([100.0, 100.0]) + 50.0 * np.stack([np.sin(a), np.cos(a)], axis=1)
    return tr
