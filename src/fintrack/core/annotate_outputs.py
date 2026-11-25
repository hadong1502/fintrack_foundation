"""DeepLabCut-format pose tables for annotation outputs."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas

    from fintrack.core.types import PoseTrack


def pose_table(track: PoseTrack, scorer: str) -> pandas.DataFrame:
    """DLC single-animal layout: columns (scorer, bodyparts, coords), index = frame number."""
    raise NotImplementedError("implemented by ticket #12 task 2")
