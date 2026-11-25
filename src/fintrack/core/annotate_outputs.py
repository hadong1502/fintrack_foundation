"""DeepLabCut-format pose tables for annotation outputs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fintrack.core.keypoints import KEYPOINTS

if TYPE_CHECKING:
    import pandas

    from fintrack.core.types import PoseTrack


def pose_table(track: PoseTrack, scorer: str) -> pandas.DataFrame:
    """DLC single-animal layout: columns (scorer, bodyparts, coords), index = frame number."""
    import pandas as pd

    columns = pd.MultiIndex.from_product(
        [[scorer], list(KEYPOINTS), ["x", "y", "likelihood"]], names=["scorer", "bodyparts", "coords"]
    )
    data = np.concatenate([np.asarray(track.xy, float), np.asarray(track.likelihood, float)[..., None]], axis=2)
    return pd.DataFrame(data.reshape(len(track.frames), -1), index=np.asarray(track.frames), columns=columns)
