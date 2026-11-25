"""Fine-tuning: train a child model package from a project's reviewed labels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from fintrack.core.types import ModelInfo

if TYPE_CHECKING:
    from fintrack.core.models import ModelLibrary
    from fintrack.core.project import Project
    from fintrack.core.types import CancelToken, ProgressCallback


@dataclass(frozen=True)
class FineTuneSettings:
    name: str
    preset: str = "standard"  # "quick" | "standard" | "thorough"
    training_data: str = "replay"  # "replay" | "full" | "none"
    test_fraction: float = 0.10
    min_test_frames: int = 5


@dataclass(frozen=True)
class FineTuneResult:
    model: ModelInfo
    heldout_error_px: float
    parent_heldout_error_px: float


def fine_tune(
    project: Project,
    parent: ModelInfo,
    library: ModelLibrary,
    settings: FineTuneSettings,
    progress: ProgressCallback | None = None,
    cancel: CancelToken | None = None,
    device: str | None = None,
) -> FineTuneResult:
    raise NotImplementedError("implemented by ticket #13")
