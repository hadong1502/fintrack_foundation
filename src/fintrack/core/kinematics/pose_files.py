"""Reading pose files (fintrack outputs and DeepLabCut single-animal files), their fps, and discovery from runs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from fintrack.core.annotate import output_paths
from fintrack.core.keypoints import KEYPOINTS
from fintrack.core.kinematics.types import PoseFileEntry, PoseFileError
from fintrack.core.types import PoseTrack

if TYPE_CHECKING:
    from fintrack.core.project import Project


def _read_table(path: Path):
    import pandas as pd

    try:
        if path.suffix.lower() == ".csv":
            with open(path, encoding="utf-8") as f:
                head = [f.readline().split(",")[0].strip() for _ in range(4)]
            if len(head) > 1 and head[1] == "individuals":
                raise PoseFileError(f"{path.name}: multi-animal files are not supported")
            return pd.read_csv(path, header=[0, 1, 2], index_col=0)
        return pd.read_hdf(path)
    except PoseFileError:
        raise
    except Exception as e:  # unreadable or not a table
        raise PoseFileError(f"{path.name}: cannot be read as a pose file ({e})") from e


def read_pose_file(path: str | os.PathLike, likelihood_cutoff: float | None = None) -> PoseTrack:
    """A DLC single-animal table in fintrack's keypoint order; likelihood < cut-off turns the point's xy to NaN."""
    import pandas as pd

    path = Path(path)
    table = _read_table(path)
    cols = table.columns
    if not isinstance(cols, pd.MultiIndex):
        raise PoseFileError(f"{path.name}: not a pose table")
    if cols.nlevels != 3:
        if "individuals" in cols.names or cols.nlevels == 4:
            raise PoseFileError(f"{path.name}: multi-animal files are not supported")
        raise PoseFileError(f"{path.name}: not a single-animal pose table")
    parts = {(str(b), str(c)): col for col in cols for b, c in [(col[1], col[2])]}
    missing = [k for k in KEYPOINTS if not all((k, c) in parts for c in ("x", "y", "likelihood"))]
    if missing:
        raise PoseFileError(f"{path.name}: missing keypoints: {', '.join(missing)}")
    n = len(table)
    xy = np.empty((n, len(KEYPOINTS), 2))
    lik = np.empty((n, len(KEYPOINTS)))
    for k, name in enumerate(KEYPOINTS):
        xy[:, k, 0] = table[parts[(name, "x")]].to_numpy(float)
        xy[:, k, 1] = table[parts[(name, "y")]].to_numpy(float)
        lik[:, k] = table[parts[(name, "likelihood")]].to_numpy(float)
    try:
        frames = np.asarray(table.index, dtype=np.int64)
    except (TypeError, ValueError):
        frames = np.arange(n)
    if likelihood_cutoff is not None:
        with np.errstate(invalid="ignore"):
            xy[lik < likelihood_cutoff] = np.nan
    return PoseTrack(frames=frames, xy=xy, likelihood=lik)


def _json_fps(path: Path) -> float | None:
    try:
        fps = json.loads(path.read_text(encoding="utf-8")).get("fps")
        return float(fps) if fps else None
    except (OSError, ValueError, AttributeError, TypeError):
        return None


def pose_file_fps(path: str | os.PathLike, project: Project | None = None) -> float | None:
    """fps from the json beside a fintrack output, else from the project video whose stem prefixes the file name."""
    path = Path(path)
    sidecar = path.with_suffix(".json")
    if sidecar.is_file():
        fps = _json_fps(sidecar)
        if fps is not None:
            return fps
    if project is not None:
        best = None
        for v in project.videos():
            stem = v.path.stem
            if stem and path.name.startswith(stem) and v.fps > 0 and (best is None or len(stem) > len(best[0])):
                best = (stem, float(v.fps))
        if best:
            return best[1]
    return None


def _key(p: str | os.PathLike) -> str:
    return os.path.normcase(str(Path(p)))


def discover_pose_files(project: Project) -> list[PoseFileEntry]:
    """One entry per (project video, successful run); per video newest run first."""
    runs = list(reversed(project.run_history()))
    resolved = []
    for run in runs:
        outs = output_paths(run.get("videos", []), run["output_dir"])
        index = {}
        for i, v in enumerate(run.get("videos", [])):
            index.setdefault(_key(v), i)
        ok = {_key(r["video"]) for r in run.get("results", []) if r.get("ok")}
        resolved.append((run, outs, index, ok))
    entries = []
    for video in project.videos():
        k = _key(video.path)
        for run, outs, index, ok in resolved:
            if k in ok and k in index:
                h5 = outs[index[k]]["h5"]
                entries.append(
                    PoseFileEntry(
                        path=h5,
                        source="run",
                        video_id=video.video_id,
                        run_date=run.get("date"),
                        fps=_json_fps(outs[index[k]]["json"]),
                    )
                )
    return entries
