"""Annotation run: a model over many videos, writing pose files and optional labeled videos and reports."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from fintrack.core.filters import FilterSettings

if TYPE_CHECKING:
    from fintrack.core.recipe import AdjustmentRecipe
    from fintrack.core.types import CancelToken, ModelInfo, ProgressCallback


@dataclass(frozen=True)
class AnnotationSettings:
    tail_chain: bool = True
    filters: FilterSettings = FilterSettings()
    labeled_video: bool = False
    quality_report: bool = False

    def to_dict(self) -> dict:
        """A JSON-ready dict; filters nested as FilterSettings.to_dict()."""
        raise NotImplementedError("implemented by ticket #7")

    @classmethod
    def from_dict(cls, d: dict) -> AnnotationSettings:
        """Inverse of to_dict. Missing keys take their defaults; unknown keys raise ValueError."""
        raise NotImplementedError("implemented by ticket #7")


@dataclass(frozen=True)
class VideoResult:
    video: Path
    ok: bool
    outputs: tuple[Path, ...] = ()
    error: str | None = None


def annotate_videos(
    videos: Sequence[tuple[str | os.PathLike, AdjustmentRecipe]],
    model: ModelInfo,
    output_dir: str | os.PathLike,
    settings: AnnotationSettings = AnnotationSettings(),
    progress: ProgressCallback | None = None,
    cancel: CancelToken | None = None,
    device: str | None = None,
) -> list[VideoResult]:
    """Writes <stem>_fintrack.h5/.csv/.json (+ optional _fintrack_labeled.mp4, _fintrack_quality.html)."""
    raise NotImplementedError("implemented by ticket #12")
