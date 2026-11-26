"""Fine-tuning: train a child model package from a project's reviewed labels."""

from __future__ import annotations

import random
import shutil
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

import numpy as np

from fintrack.core.errors import FineTuneCancelled, ModelError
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
    # repeat each training new label so new labels make up about a third of each epoch (replay / full only)
    weight_new_labels: bool = False


@dataclass(frozen=True)
class FineTuneResult:
    model: ModelInfo
    heldout_error_px: float  # NaN when the held-out scoring failed (see evaluation_error)
    parent_heldout_error_px: float
    evaluation_error: str | None = None  # why a held-out error could not be measured; the model is registered anyway


_predictor_factory = Predictor  # test seam: (ModelInfo, device) -> object with predict(frames)

_WRITE_END, _TRAIN_END = 0.05, 0.90  # progress shares: write data | DeepLabCut training | evaluation
_LOSS_EVERY = 25  # steps per reported loss (mean of those steps)


def repeat_factor(n_train_new: int, n_extra: int, training_data: str, weight_new_labels: bool) -> int:
    """How often each training new label is used per epoch: max(1, round(n_extra / (2 * n_train_new))) when weighting
    is on with replay or full training data (new labels then make up about a third of each epoch), else 1."""
    if not weight_new_labels or training_data not in ("replay", "full") or n_train_new <= 0:
        return 1
    return max(1, round(n_extra / (2 * n_train_new)))


def _training_text(plan: FineTunePlan, training_data: str) -> str:
    n_videos = len({vid for vid, _ in plan.train})
    text = f"{plan.n_train_new} new labels ({n_videos} video{'' if n_videos == 1 else 's'})"
    if plan.repeat_new > 1:
        text += f" x{plan.repeat_new}"
    if training_data == "replay":
        return f"{text} + replay set ({plan.n_extra} frames)"
    if training_data == "full":
        return f"{text} + full base training set ({plan.n_extra} frames)"
    return f"{text} only"


def _project_id(project: Project) -> str:
    return str(Path(project.folder).resolve())


def _parse_key(text: str) -> tuple[str, int]:
    vid, _, frame = str(text).rpartition(":")
    return vid, int(frame)


def _lineage_keys(parent: ModelInfo, project: Project, field: str) -> list[str]:
    """The parent's recorded `heldout` / `trained_on` keys when it was trained on this project, else []."""
    if parent.settings.get("project") != _project_id(project):
        return []
    value = parent.settings.get(field)
    return [str(k) for k in value] if isinstance(value, list) else []


def free_model_name(library: ModelLibrary, name: str) -> str:
    """`name`, or the first free `<name>-2`, `<name>-3`, ... when the library already has a model of that name."""
    taken = {m.name for m in library.list()}
    candidate, n = name, 1
    while candidate in taken:
        n += 1
        candidate = f"{name}-{n}"
    return candidate


def _heldout_error(info: ModelInfo, device: str, frames: dict, truth: dict) -> float:
    predictor = _predictor_factory(info, device)
    keys = sorted(frames)
    poses = predictor.predict([frames[k] for k in keys])
    del predictor
    return mean_pixel_error(truth, {k: p.pose for k, p in zip(keys, poses)})


def fine_tune(
    project: Project,
    parent: ModelInfo,
    library: ModelLibrary,
    settings: FineTuneSettings,
    progress: ProgressCallback | None = None,
    cancel: CancelToken | None = None,
    device: str | None = None,
) -> FineTuneResult:
    """Train a child of `parent` on the project's approved labels (held-out frames excluded), score it and the parent
    on the held-out frames, and register it in `library`. FineTuneCancelled when `cancel` is set; nothing is registered.
    """
    import time

    import cv2
    import yaml

    from fintrack.core import finetune_dlc
    from fintrack.core.device import select_device
    from fintrack.core.finetune_data import (
        default_full_set_dir,
        full_set_frames,
        make_temp_root,
        sweep_temp_roots,
        write_full_set,
        write_new_labels,
        write_repeats,
        write_replay,
    )
    from fintrack.core.models import _rmtree, write_model_package
    from fintrack.core.types import Progress

    top = 0.0

    def report(fraction: float, message: str, loss: float | None = None) -> None:
        nonlocal top
        top = max(top, min(1.0, fraction))
        if progress is not None:
            progress(Progress(top, message, loss))

    def check_cancel() -> None:
        if cancel is not None and cancel.cancelled:
            raise FineTuneCancelled("fine-tuning cancelled")

    sweep_temp_roots(library.root)
    plan = plan_fine_tune(project, parent, library, settings)
    resolved = select_device(device).device  # what training really runs on (CPU when CUDA is unavailable)
    if device is not None and device.startswith("cuda") and not resolved.startswith("cuda"):
        report(0.0, "No GPU available: training on the CPU")
    report(0.0, "Preparing training data")
    root = make_temp_root(library.root)
    try:
        check_cancel()
        # work from a copy: removing the parent from the library mid-run must not lose the child
        copy_dir = root / "parent"
        copy_dir.mkdir()
        for file in ("weights.pt", "pytorch_config.yaml"):
            shutil.copyfile(parent.path / file, copy_dir / file)
        original_parent, parent = parent, replace(parent, path=copy_dir)
        check_cancel()
        labeled = root / "labeled-data"
        labels = project.approved_labels()
        mapping = write_new_labels(project, labels, labeled, check_cancel)
        base = next((m for m in library.list() if m.is_base), None)
        if settings.training_data == "replay":
            write_replay(library.replay_set(base.name), labeled, check_cancel)
        elif settings.training_data == "full":
            folder = settings.full_set_dir if settings.full_set_dir is not None else default_full_set_dir(library)
            shuffle = int((base or parent).settings.get("shuffle", 1))
            write_full_set(full_set_frames(folder, shuffle), labeled, check_cancel)
        if plan.repeat_new > 1:  # "Give new labels more weight": copies of the training new labels, never held-out ones
            if set(plan.train) & set(plan.heldout):
                raise RuntimeError("a held-out frame is in the training set")
            write_repeats(labeled, {mapping[key] for key in plan.train}, plan.repeat_new, check_cancel)
        report(_WRITE_END - 0.01, "Writing the DeepLabCut project")
        folders = sorted(p.name for p in labeled.iterdir() if p.is_dir())
        config = finetune_dlc.build_dlc_project(root, folders)
        heldout_keys = {mapping[key] for key in plan.heldout}
        generated = finetune_dlc.create_dataset(config, heldout_keys)
        parent_cfg = yaml.safe_load((parent.path / "pytorch_config.yaml").read_text(encoding="utf-8")) or {}
        parent_batch = int((parent_cfg.get("train_settings") or {}).get("batch_size", 1))
        batch_size = finetune_dlc.training_batch_size(resolved, parent_batch)
        finetune_dlc.write_train_config(generated, parent, plan.epochs, batch_size)
        report(_WRITE_END, "Training")
        check_cancel()

        window: list[float] = []
        seen = 0

        def share(epoch: int, step: int, steps: int) -> float:
            return _WRITE_END + (_TRAIN_END - _WRITE_END) * (epoch - 1 + step / max(1, steps)) / plan.epochs

        def on_step(epoch: int, step: int, steps: int, loss: float) -> None:
            nonlocal seen
            check_cancel()
            window.append(float(loss))
            seen += 1
            if seen % _LOSS_EVERY == 0:
                report(share(epoch, step, steps), f"Training epoch {epoch}/{plan.epochs}", float(np.mean(window)))
                window.clear()

        def on_epoch(epoch: int, loss: float) -> None:
            window.clear()
            report(share(epoch, 1, 1), f"Epoch {epoch}/{plan.epochs} done", float(loss))
            check_cancel()

        started = time.monotonic()
        snapshot = finetune_dlc.train(config, resolved, on_step, on_epoch)
        train_seconds = time.monotonic() - started
        check_cancel()

        # from here on the trained model is never lost: a scoring error leaves NaN and is reported
        report(_TRAIN_END, "Scoring on the held-out frames")
        parent_config = parent.path / "pytorch_config.yaml"
        child_error = parent_error = float("nan")
        eval_errors: list[str] = []
        truth = {(vid, f): labels[vid][f] for vid, f in plan.heldout}
        frames = None
        try:
            frames = {}
            for vid, f in plan.heldout:
                data = np.fromfile(str(project.label_image_path(vid, f)), np.uint8)
                frame = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
                if frame is None:
                    raise ValueError(f"cannot decode the label image of {vid} frame {f}")
                frames[(vid, f)] = frame
        except Exception as exc:  # noqa: BLE001  (a half-written or missing label PNG)
            frames = None
            eval_errors.append(f"reading the held-out frames failed: {exc}")
        if frames is not None:
            try:
                eval_info = write_model_package(
                    root / "eval" / settings.name, name=settings.name, weights=snapshot, config=parent_config,
                    parent=parent.name,
                )
                child_error = _heldout_error(eval_info, resolved, frames, truth)
            except Exception as exc:  # noqa: BLE001  (e.g. out of GPU memory)
                eval_errors.append(f"scoring the new model failed: {exc}")
            check_cancel()
            report(0.95, "Scoring the parent on the held-out frames")
            try:
                parent_error = _heldout_error(parent, resolved, frames, truth)
            except Exception as exc:  # noqa: BLE001
                eval_errors.append(f"scoring the parent failed: {exc}")
        check_cancel()
        evaluation_error = "; ".join(eval_errors) or None

        def finite(x: float) -> float | None:
            return float(x) if np.isfinite(x) else None

        record = {
            "preset": settings.preset, "epochs": plan.epochs, "learning_rate": LEARNING_RATE,
            "batch_size": batch_size, "training_data": settings.training_data, "n_train_new": plan.n_train_new,
            "n_extra": plan.n_extra, "n_test": plan.n_test,
            "weight_new_labels": settings.weight_new_labels, "repeat_new": plan.repeat_new,
            "heldout": [f"{vid}:{frame}" for vid, frame in plan.heldout], "split_seed": SPLIT_SEED,
            "device": resolved, "train_seconds": train_seconds, "parent_heldout_error_px": finite(parent_error),
            "evaluation_error": evaluation_error,
            "project": _project_id(project),
            "trained_on": sorted(
                set(_lineage_keys(original_parent, project, "trained_on"))
                | {f"{vid}:{frame}" for vid, frame in plan.train}
            ),
        }
        name = free_model_name(library, settings.name)  # someone may have registered the name during training
        package = root / "pkg" / name
        write_model_package(
            package, name=name, weights=snapshot, config=parent_config, parent=parent.name,
            training_data=_training_text(plan, settings.training_data), settings=record,
            heldout_error_px=finite(child_error),
        )
        try:
            info = library.register(package)
        except Exception as exc:  # noqa: BLE001  (never lose a trained model)
            kept = Path(library.root) / f"failed-{name}-{datetime.now():%Y%m%d-%H%M%S}"
            try:
                shutil.move(str(package), str(kept))
            except OSError as move_exc:
                raise ModelError(
                    f"The model was trained but could not be registered ({exc}) or saved ({move_exc})."
                ) from exc
            raise ModelError(
                f"The model was trained but could not be registered ({exc}). It was kept at {kept}. "
                "Import it from the Models tab to keep it."
            ) from exc
        done = f"Done: held-out error {child_error:.1f} px (parent {parent_error:.1f} px)"
        report(1.0, done if evaluation_error is None else f"{done}; {evaluation_error}")
        return FineTuneResult(info, child_error, parent_error, evaluation_error)
    finally:
        try:
            _rmtree(root)
        except OSError:
            pass  # a locked file: the next fine-tune sweeps it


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
    from fintrack.core.models import ModelLibrary
    from fintrack.core.project import Project

    project = Project.open(project_dir, lock=False)  # the app that started the job holds the lock; this only reads
    library = ModelLibrary(library_root)
    try:
        return fine_tune(project, library.get(parent_name), library, settings, progress, cancel, device)
    except FineTuneCancelled:
        return None


@dataclass(frozen=True)
class FineTunePlan:
    n_approved: int
    n_test: int
    n_train_new: int
    n_extra: int
    epochs: int
    heldout: tuple[tuple[str, int], ...]  # (video_id, frame), sorted
    train: tuple[tuple[str, int], ...]  # sorted
    repeat_new: int = 1  # times each training new label is used per epoch ("Give new labels more weight")

    @property
    def n_train(self) -> int:
        """Training images per epoch, repeats included."""
        return self.n_train_new * self.repeat_new + self.n_extra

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


def lineage_split(
    keys, parent: ModelInfo, project: Project, test_fraction: float, min_test_frames: int
) -> tuple[list, list]:
    """(train, test) for a parent trained on this project: the parent's held-out frames that are still approved stay
    held out, nothing the parent trained on is held out, and the rest is topped up (seeded) to the usual count."""
    ordered = sorted(set(keys))
    try:
        trained = {_parse_key(k) for k in _lineage_keys(parent, project, "trained_on")}
        previous = {_parse_key(k) for k in _lineage_keys(parent, project, "heldout")}
    except ValueError:
        return heldout_split(ordered, test_fraction, min_test_frames)
    if not trained and not previous:
        return heldout_split(ordered, test_fraction, min_test_frames)
    n = len(ordered)
    eligible = [k for k in ordered if k not in trained]
    if len(eligible) < min_test_frames:
        raise ModelError(
            f"Add at least {min_test_frames - len(eligible)} new labels that {parent.name} was not trained on."
        )
    held = {k for k in eligible if k in previous}
    n_test = min(max(min_test_frames, round(test_fraction * n)), n - 1, len(eligible))
    need = n_test - len(held)
    if need > 0:
        rest = [k for k in eligible if k not in held]
        held |= set(random.Random(SPLIT_SEED).sample(rest, need))
    return [k for k in ordered if k not in held], [k for k in ordered if k in held]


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
    train, test = lineage_split(keys, parent, project, settings.test_fraction, settings.min_test_frames)
    repeat = repeat_factor(len(train), n_extra, settings.training_data, settings.weight_new_labels)
    return FineTunePlan(
        n_approved=len(keys),
        n_test=len(test),
        n_train_new=len(train),
        n_extra=n_extra,
        epochs=PRESET_EPOCHS[settings.training_data][settings.preset],
        heldout=tuple(test),
        train=tuple(train),
        repeat_new=repeat,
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
