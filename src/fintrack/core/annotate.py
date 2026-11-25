"""Annotation run: a model over many videos, writing pose files and optional labeled videos and reports."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

import fintrack

from fintrack.core.annotate_outputs import Cancelled, pose_table, write_labeled_video, write_quality_report
from fintrack.core.filters import FilterSettings, apply_filters  # tests monkeypatch annotate.apply_filters
from fintrack.core.predictor import batch_size_for
from fintrack.core.recipe import apply_recipe, compute_background, crop_offset
from fintrack.core.tailchain import tail_chain_search
from fintrack.core.types import PoseTrack, Progress
from fintrack.core.video import VideoSource

if TYPE_CHECKING:
    from fintrack.core.recipe import AdjustmentRecipe
    from fintrack.core.predictor import Predictor
    from fintrack.core.types import CancelToken, ModelInfo, ProgressCallback


@dataclass(frozen=True)
class AnnotationSettings:
    tail_chain: bool = True
    filters: FilterSettings = FilterSettings()
    labeled_video: bool = False
    quality_report: bool = False

    def to_dict(self) -> dict:
        """A JSON-ready dict; filters nested as FilterSettings.to_dict()."""
        return {
            "tail_chain": self.tail_chain,
            "filters": self.filters.to_dict(),
            "labeled_video": self.labeled_video,
            "quality_report": self.quality_report,
        }

    @classmethod
    def from_dict(cls, d: dict) -> AnnotationSettings:
        """Inverse of to_dict. Missing keys take their defaults; unknown keys raise ValueError."""
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown annotation settings: {sorted(unknown)}")
        kwargs: dict = {}
        for name in ("tail_chain", "labeled_video", "quality_report"):
            if name in d:
                if not isinstance(d[name], bool):
                    raise ValueError(f"{name} must be true or false, got {d[name]!r}")
                kwargs[name] = d[name]
        if "filters" in d:
            kwargs["filters"] = FilterSettings.from_dict(d["filters"])
        return cls(**kwargs)


@dataclass(frozen=True)
class VideoResult:
    video: Path
    ok: bool
    outputs: tuple[Path, ...] = ()
    error: str | None = None


GAP_FILLED_LIKELIHOOD: float = 0.0  # likelihood written for gap-filled points


_Cancelled = Cancelled


class _Box:
    """Holds the predictor, which is loaded on the first readable video when none was passed in."""

    def __init__(self, value):
        self.value = value
        self.error: Exception | None = None  # a failed load is not retried


def split_progress(fraction: float, n_videos: int) -> tuple[int, float]:
    """Overall fraction -> (video_index, video_fraction); index clamped to n_videos - 1."""
    scaled = fraction * n_videos
    index = min(max(int(scaled), 0), n_videos - 1)
    return index, scaled - index


def output_paths(videos: Sequence[str | os.PathLike], output_dir: str | os.PathLike) -> list[dict[str, Path]]:
    """Per video the keys h5, csv, json, labeled, quality; repeated stems get _2, _3 ... in run order."""
    out = Path(output_dir)
    used: set[str] = set()  # compared case-insensitively: Windows and macOS treat V and v as one file
    result = []
    for v in videos:
        stem = Path(v).stem
        name, k = stem, 1
        while name.casefold() in used:
            k += 1
            name = f"{stem}_{k}"
        used.add(name.casefold())
        base = f"{name}_fintrack"
        result.append(
            {
                "h5": out / f"{base}.h5",
                "csv": out / f"{base}.csv",
                "json": out / f"{base}.json",
                "labeled": out / f"{base}_labeled.mp4",
                "quality": out / f"{base}_quality.html",
            }
        )
    return result


def run_annotation(progress, cancel, videos, model, output_dir, settings, device=None) -> list[VideoResult]:
    """Job adapter for JobRunner.submit: calls annotate_videos(videos, model, output_dir, settings, progress, cancel, device)."""
    return annotate_videos(videos, model, output_dir, settings, progress, cancel, device)


def _filters_off(f: FilterSettings) -> bool:
    # Gap fill only runs together with a speed limit, so max_gap does not matter here.
    return f.likelihood_cutoff is None and f.max_speed is None


def _annotate_one(index, n_videos, path, recipe, model, paths, settings, progress, cancel, box, batch_size, device, scorer):
    """Annotate one video and return its output files. Raises _Cancelled. Temporary files are removed on any exit."""
    name = Path(path).name

    scale = 0.8 if settings.labeled_video else 1.0  # the labeled video takes the last 0.2 of the video

    def report(k: int, total: int) -> None:
        if progress is not None:
            progress(Progress((index + scale * k / total) / n_videos, f"Video {index + 1}/{n_videos} {name}: frame {k}/{total}"))

    with VideoSource(path) as video:
        total = video.n_frames
        fps = video.fps
        background = compute_background(video) if recipe.motion_view else None
        offset = crop_offset(recipe)
        if recipe.crop is not None:
            height, width = recipe.crop[3], recipe.crop[2]
        else:
            height, width = video.height, video.width
        bs = batch_size if batch_size is not None else batch_size_for(height, width)
        if box.error is not None:
            raise box.error
        if box.value is None:
            from fintrack.core.predictor import Predictor

            try:
                box.value = Predictor(model, device, batch_size=bs)
            except Exception as err:
                box.error = err
                raise
        box.value.batch_size = bs

        poses = []  # only poses are kept, never frames or score maps
        for start in range(0, total, bs):
            report(start, total)
            if cancel is not None and cancel.cancelled:
                raise _Cancelled
            chunk = [apply_recipe(video.frame(i), recipe, background) for i in range(start, min(start + bs, total))]
            for pr in box.value.predict(chunk, return_scoremaps=settings.tail_chain, offset=offset):
                poses.append(tail_chain_search(pr.scoremaps) if settings.tail_chain else pr.pose)
        report(total, total)
        if cancel is not None and cancel.cancelled:  # cancelled during the last batch: discard the video
            raise _Cancelled

    xy = np.stack([np.asarray(p.xy, dtype=float) for p in poses])
    lik = np.stack([np.asarray(p.likelihood, dtype=float) for p in poses])
    track = PoseTrack(frames=np.arange(total, dtype=np.int64), xy=xy, likelihood=lik)
    flags = np.zeros(lik.shape, dtype=bool)
    if not _filters_off(settings.filters):
        filtered = apply_filters(track, settings.filters)  # one call over the whole video
        track, flags = filtered.track, np.asarray(filtered.flags, dtype=bool)
    table = pose_table(track, scorer)

    dev = getattr(box.value, "device", None)
    keys = ("h5", "csv", "json")
    if settings.labeled_video:
        keys += ("labeled",)
    if settings.quality_report:
        keys += ("quality",)
    record = {
        "video": str(Path(path).resolve()),
        "model": {"name": model.name, "parent": model.parent, "created": model.created},
        "recipe": recipe.to_dict(),
        "settings": settings.to_dict(),
        "app_version": fintrack.__version__,
        "date": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "fps": fps,
        "n_frames": total,
        "device": getattr(dev, "device", device),
        "scorer": scorer,
        "outputs": [paths[k].name for k in keys],
        "gap_filled_likelihood": GAP_FILLED_LIKELIHOOD,
    }
    parts = {k: paths[k].with_name(paths[k].name + ".part") for k in keys}
    if "labeled" in parts:  # OpenCV picks the container from the extension, so keep .mp4 last
        parts["labeled"] = paths["labeled"].with_name(paths["labeled"].stem + ".part.mp4")
    renamed: list[Path] = []
    try:
        if settings.labeled_video:

            def labeled_progress(f: float) -> None:
                if progress is not None:
                    progress(Progress((index + 0.8 + 0.2 * f) / n_videos, f"Video {index + 1}/{n_videos} {name}: labeled video"))

            with VideoSource(path) as video:  # original, unadjusted frames
                write_labeled_video(video, track, flags, parts["labeled"], labeled_progress, cancel)
        if settings.quality_report:
            with VideoSource(path) as video:
                write_quality_report(video, track, flags, parts["quality"], f"FinTrack quality report: {name} ({model.name})")
        if cancel is not None and cancel.cancelled:
            raise _Cancelled
        table.to_hdf(parts["h5"], key="df_with_missing", format="table", mode="w")
        table.to_csv(parts["csv"])
        parts["json"].write_text(json.dumps(record, indent=2), encoding="utf-8")
        for k in keys:
            os.replace(parts[k], paths[k])
            renamed.append(paths[k])
    except BaseException:
        for done in renamed:  # a video either has all its files or none
            done.unlink(missing_ok=True)
        raise
    finally:
        for part in parts.values():
            part.unlink(missing_ok=True)
    return tuple(paths[k] for k in keys)


def annotate_videos(
    videos: Sequence[tuple[str | os.PathLike, AdjustmentRecipe]],
    model: ModelInfo,
    output_dir: str | os.PathLike,
    settings: AnnotationSettings = AnnotationSettings(),
    progress: ProgressCallback | None = None,
    cancel: CancelToken | None = None,
    device: str | None = None,
    *,
    predictor: Predictor | None = None,
    batch_size: int | None = None,
) -> list[VideoResult]:
    """Writes <stem>_fintrack.h5/.csv/.json (+ optional _fintrack_labeled.mp4, _fintrack_quality.html).

    Every file is written as .part and renamed at the end; on failure or cancel none of a video's files remain.
    """
    n = len(videos)
    all_paths = output_paths([v for v, _ in videos], output_dir)
    scorer = f"fintrack_{model.name}"
    box = _Box(predictor)
    results: list[VideoResult] = []
    problem = _check_output_dir(Path(output_dir))
    if problem is not None:
        return [VideoResult(Path(v), False, error=problem) for v, _ in videos]
    saved_batch_size = getattr(predictor, "batch_size", None)
    try:
        _run_videos(videos, all_paths, n, model, settings, progress, cancel, box, batch_size, device, scorer, results)
    finally:
        if predictor is not None and saved_batch_size is not None:
            predictor.batch_size = saved_batch_size  # a caller's predictor is left as it was
    return results


def _check_output_dir(out: Path) -> str | None:
    """None when `out` exists (or can be created) and a file can be written there, else a one-line message."""
    try:
        out.mkdir(parents=True, exist_ok=True)
        probe = out / f".fintrack_write_test_{os.getpid()}"
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as err:
        reason = " ".join(str(err).split())
        return f"Cannot write to output folder {out}: {reason}"
    return None


def _run_videos(videos, all_paths, n, model, settings, progress, cancel, box, batch_size, device, scorer, results):
    for i, ((path, recipe), paths) in enumerate(zip(videos, all_paths)):
        try:
            outputs = _annotate_one(i, n, path, recipe, model, paths, settings, progress, cancel, box, batch_size, device, scorer)
            results.append(VideoResult(Path(path), True, outputs))
        except _Cancelled:
            results.append(VideoResult(Path(path), False, error="cancelled"))
            return
        except Exception as err:
            results.append(VideoResult(Path(path), False, error=f"{path}: {err}"))
        if progress is not None:
            progress(Progress((i + 1) / n, f"Video {i + 1}/{n} {Path(path).name}: done"))
