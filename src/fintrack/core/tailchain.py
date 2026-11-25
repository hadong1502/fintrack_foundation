"""Tail-chain search: place each tail keypoint at the best score within a radius of the previous one."""

from __future__ import annotations

from fintrack.core.types import Pose, ScoreMaps

SEGMENT_PER_HEAD: float = 0.6  # tail segment length estimate as a fraction of head length
TAIL1_RADIUS_FACTOR: float = 2.0  # swim bladder -> tail1 search radius multiplier
MIN_RADIUS_CELLS: float = 2.0  # smallest search radius, in heatmap cells


def global_decode(scoremaps: ScoreMaps) -> Pose:
    raise NotImplementedError("implemented by ticket #6")


def tail_chain_search(scoremaps: ScoreMaps, radius_segments: float = 1.75) -> Pose:
    raise NotImplementedError("implemented by ticket #6")
