"""Tail-chain search: place each tail keypoint at the best score within a radius of the previous one."""

from __future__ import annotations

from fintrack.core.types import Pose, ScoreMaps


def tail_chain_search(scoremaps: ScoreMaps, radius_segments: float = 1.75) -> Pose:
    raise NotImplementedError("implemented by ticket #6")
