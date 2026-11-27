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


PICKLED_H5 = "This .h5 file stores Python objects; fintrack won't open it for safety."


def _refuse_pickled_objects(path: Path) -> None:
    """Raise PoseFileError when the HDF5 file holds pickled Python objects (VLArray nodes of ObjectAtom), which
    pandas would unpickle, running code from the file. Pose tables (DLC files, fintrack outputs) hold none."""
    import tables

    with tables.open_file(str(path), mode="r") as h5:
        for node in h5.walk_nodes("/"):
            if isinstance(node, tables.VLArray) and isinstance(node.atom, tables.ObjectAtom):
                raise PoseFileError(PICKLED_H5)


def _read_table(path: Path):
    import pandas as pd

    try:
        if path.suffix.lower() == ".csv":
            with open(path, encoding="utf-8") as f:
                head = [f.readline().split(",")[0].strip() for _ in range(4)]
            if len(head) > 1 and head[1] == "individuals":
                raise PoseFileError(f"{path.name}: multi-animal files are not supported")
            return pd.read_csv(path, header=[0, 1, 2], index_col=0)
        _refuse_pickled_objects(path)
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


def _json_unreadable(path: Path) -> bool:
    """Whether the json exists but can't be read as a JSON object (then fps is asked, never guessed)."""
    if not path.is_file():
        return False
    try:
        return not isinstance(json.loads(path.read_text(encoding="utf-8")), dict)
    except (OSError, ValueError):
        return True


def _stem_matches(name: str, stem: str) -> bool:
    """Whether a pose-file name starts with a whole video stem: the next character ends the stem (not a letter or
    digit, so fish10_dlc.h5 doesn't match fish1), or DeepLabCut's "DLC" scorer follows directly."""
    if not stem or not name.startswith(stem):
        return False
    rest = name[len(stem):]
    return rest == "" or not rest[0].isalnum() or rest.startswith("DLC")


def _video_fps(path: Path, project: Project) -> float | None:
    """fps of the project video with the exact stem, else the one with the longest whole-stem prefix."""
    videos = [v for v in project.videos() if v.fps > 0]
    exact = [v for v in videos if v.path.stem == path.stem]
    if exact:
        return float(exact[0].fps)
    best = None
    for v in videos:
        stem = v.path.stem
        if _stem_matches(path.name, stem) and (best is None or len(stem) > len(best[0])):
            best = (stem, float(v.fps))
    return best[1] if best else None


def pose_file_fps(path: str | os.PathLike, project: Project | None = None) -> float | None:
    """fps from the json beside a fintrack output, else from the project video whose stem matches the file name."""
    path = Path(path)
    sidecar = path.with_suffix(".json")
    if sidecar.is_file():
        fps = _json_fps(sidecar)
        if fps is not None:
            return fps
    if project is not None:
        return _video_fps(path, project)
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
                h5, sidecar = outs[index[k]]["h5"], outs[index[k]]["json"]
                fps = _json_fps(sidecar)
                if fps is None and not _json_unreadable(sidecar) and video.fps > 0:
                    fps = float(video.fps)  # the run's json is gone or has no fps: the run's own video
                entries.append(
                    PoseFileEntry(
                        path=h5,
                        source="run",
                        video_id=video.video_id,
                        run_date=run.get("date"),
                        fps=fps,
                    )
                )
    return entries
