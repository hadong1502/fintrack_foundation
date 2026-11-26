"""Fine-tuning: train a child model package from a project's reviewed labels."""

from __future__ import annotations

import random
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar

import numpy as np

from fintrack.core.errors import ModelError
from fintrack.core.predictor import Predictor
from fintrack.core.types import ModelInfo

if TYPE_CHECKING:
    from fintrack.core.models import ModelLibrary
    from fintrack.core.project import Project
    from fintrack.core.types import CancelToken, Pose, ProgressCallback

K = TypeVar("K", bound=Hashable)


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


_predictor_factory = Predictor  # test seam: (ModelInfo, device) -> object with predict(frames)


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


def run_fine_tune(
    progress,
    cancel,
    project_dir: str,
    parent_name: str,
    library_root: str,
    settings: FineTuneSettings,
    device: str | None = None,
) -> FineTuneResult | None:
    """JobRunner adapter: reopen project and library by path; None when cancelled."""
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
        return self.n_train_new + self.n_extra

    def estimate_seconds(self, device: str) -> float:
        per_image = SECONDS_PER_IMAGE["cpu" if device == "cpu" else "cuda"]
        return FIXED_OVERHEAD_S + self.epochs * self.n_train * per_image


def heldout_split(keys, test_fraction: float, min_test_frames: int, seed: int = SPLIT_SEED) -> tuple[list, list]:
    """(train, test): max(min_test_frames, round(test_fraction * N)) keys held out, sampled from the sorted keys."""
    ordered = sorted(set(keys))
    n = len(ordered)
    if n < min_test_frames + 1:
        raise ValueError(f"need at least {min_test_frames + 1} frames to hold out {min_test_frames}; got {n}")
    n_test = min(max(min_test_frames, round(test_fraction * n)), n - 1)
    test = set(random.Random(seed).sample(ordered, n_test))
    return [k for k in ordered if k not in test], [k for k in ordered if k in test]


def plan_fine_tune(
    project: Project, parent: ModelInfo, library: ModelLibrary, settings: FineTuneSettings
) -> FineTunePlan:
    from fintrack.core.finetune_data import default_full_set_dir, full_set_count, full_set_status, replay_frame_count
    from fintrack.core.models import _check_name

    if settings.preset not in ("quick", "standard", "thorough"):
        raise ValueError(f"unknown preset {settings.preset!r}")
    if settings.training_data not in PRESET_EPOCHS:
        raise ValueError(f"unknown training data {settings.training_data!r}")
    name = _check_name(settings.name)
    models = library.list()
    if any(m.name == name for m in models):
        raise ModelError(f"A model named {name!r} already exists; choose another name.")
    keys = sorted((vid, f) for vid, frames in project.approved_labels().items() for f in frames)
    need = settings.min_test_frames + 1
    if len(keys) < need:
        raise ModelError(f"Fine-tuning needs at least {need} approved labels; this project has {len(keys)}.")
    base = next((m for m in models if m.is_base), None)
    n_extra = 0
    if settings.training_data == "replay":
        replay = library.replay_set(base.name) if base is not None else None
        if replay is None:
            raise ModelError("The base model has no replay set; choose another kind of training data.")
        n_extra = replay_frame_count(replay)
    elif settings.training_data == "full":
        folder = settings.full_set_dir if settings.full_set_dir is not None else default_full_set_dir(library)
        shuffle = int((base or parent).settings.get("shuffle", 1))
        path, reason = full_set_status(folder, shuffle)
        if path is None:
            raise ModelError(f"Full base training set unavailable: {reason}")
        n_extra = full_set_count(path, shuffle)
    train, test = heldout_split(keys, settings.test_fraction, settings.min_test_frames)
    return FineTunePlan(
        n_approved=len(keys),
        n_test=len(test),
        n_train_new=len(train),
        n_extra=n_extra,
        epochs=PRESET_EPOCHS[settings.training_data][settings.preset],
        heldout=tuple(test),
        train=tuple(train),
    )


def mean_pixel_error(truth: Mapping[K, Pose], predicted: Mapping[K, Pose]) -> float:
    """Pooled mean Euclidean distance (px) over keypoints finite in both poses; NaN when none is comparable."""
    total, count = 0.0, 0
    for key in sorted(truth.keys() & predicted.keys()):
        a, b = np.asarray(truth[key].xy, float), np.asarray(predicted[key].xy, float)
        if a.shape != b.shape:
            raise ValueError(f"poses of {key!r} have different keypoint counts: {a.shape[0]} and {b.shape[0]}")
        ok = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
        total += float(np.linalg.norm(a[ok] - b[ok], axis=1).sum())
        count += int(ok.sum())
    return total / count if count else float("nan")
