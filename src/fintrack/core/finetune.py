"""Fine-tuning: train a child model package from a project's reviewed labels."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fintrack.core.types import ModelInfo

if TYPE_CHECKING:
    from fintrack.core.models import ModelLibrary
    from fintrack.core.project import Project
    from fintrack.core.types import CancelToken, ProgressCallback


PRESET_EPOCHS = {
    "replay": {"quick": 3, "standard": 8, "thorough": 20},
    "full": {"quick": 1, "standard": 2, "thorough": 5},
    "none": {"quick": 30, "standard": 80, "thorough": 200},
}
LEARNING_RATE = 1e-5
FINAL_LEARNING_RATE = 1e-6  # drop at int(0.8 * epochs), at least epoch 1
SECONDS_PER_IMAGE = {"cuda": 0.5, "cpu": 5.0}
FIXED_OVERHEAD_S = 60.0
SPLIT_SEED = 0


@dataclass(frozen=True)
class FineTuneSettings:
    name: str
    preset: str = "standard"  # "quick" | "standard" | "thorough"
    training_data: str = "replay"  # "replay" | "full" | "none"
    test_fraction: float = 0.10
    min_test_frames: int = 5
    full_set_dir: str | None = None  # None -> the base model's source project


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


@dataclass(frozen=True)
class FineTunePlan:
    n_approved: int
    n_test: int
    n_train_new: int
    n_extra: int
    epochs: int
    heldout: tuple[tuple[str, int], ...]  # (video_id, frame), sorted
    train: tuple[tuple[str, int], ...]  # sorted

    @property
    def n_train(self) -> int:
        raise NotImplementedError("implemented by ticket #13")

    def estimate_seconds(self, device: str) -> float:
        raise NotImplementedError("implemented by ticket #13")


def heldout_split(keys, test_fraction: float, min_test_frames: int, seed: int = SPLIT_SEED) -> tuple[list, list]:
    """(train, test)."""
    raise NotImplementedError("implemented by ticket #13")


def plan_fine_tune(
    project: Project, parent: ModelInfo, library: ModelLibrary, settings: FineTuneSettings
) -> FineTunePlan:
    raise NotImplementedError("implemented by ticket #13")


def mean_pixel_error(truth: Mapping, predicted: Mapping) -> float:
    raise NotImplementedError("implemented by ticket #13")
