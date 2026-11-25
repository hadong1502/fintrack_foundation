"""Predictor: runs a model package on recipe-adjusted frames. torch/DeepLabCut are imported lazily."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from fintrack.core.device import DeviceInfo
from fintrack.core.types import ModelInfo, Prediction


class Predictor:
    model: ModelInfo
    device: DeviceInfo
    batch_size: int

    def __init__(self, model: ModelInfo, device: str | None = None, batch_size: int = 4):
        raise NotImplementedError("implemented by ticket #6")

    def predict(
        self,
        frames: Sequence[np.ndarray],
        return_scoremaps: bool = False,
        offset: tuple[float, float] = (0.0, 0.0),
    ) -> list[Prediction]:
        """Poses for frames already adjusted (and cropped); offset = crop origin, added to every coordinate."""
        raise NotImplementedError("implemented by ticket #6")
