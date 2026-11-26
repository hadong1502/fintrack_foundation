"""Shared builders for the pose-file acceptance tests of ticket #19 (spec #16): literal synthetic tracks, pose files
written with fintrack's own writer, and projects with run history."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from synthetic import write_avi

from fintrack.core import KEYPOINTS, PoseTrack, Project, output_paths
from fintrack.core.annotate_outputs import pose_table

N = len(KEYPOINTS)
T = 5
OLD = "2026-01-01T10:00:00+01:00"
NEW = "2026-01-02T10:00:00+01:00"
NEWEST_FAILED = "2026-01-03T10:00:00+01:00"


def track() -> PoseTrack:
    """Keypoint k at frame t: x = 100 + 10k + t, y = 50 + 2k + 0.5t, likelihood 0.9, except
    (frame 1, kp 2): NaN xy and NaN likelihood; (frame 2, kp 3): gap-filled, likelihood 0.0;
    (frame 3, kp 4): likelihood 0.4."""
    t_idx, k_idx = np.meshgrid(np.arange(T), np.arange(N), indexing="ij")
    xy = np.stack([100.0 + 10 * k_idx + t_idx, 50.0 + 2 * k_idx + 0.5 * t_idx], axis=-1)
    lik = np.full((T, N), 0.9)
    xy[1, 2] = np.nan
    lik[1, 2] = np.nan
    lik[2, 3] = 0.0
    lik[3, 4] = 0.4
    return PoseTrack(frames=np.arange(T), xy=xy, likelihood=lik)


def write_fintrack_output(folder: Path, video_name: str, fps: float | None = None, *, h5=True, csv=False) -> Path:
    """Write <stem>_fintrack.h5 (and .csv, and .json with fps) the way an annotation run does; returns the h5 path."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = output_paths([video_name], folder)[0]
    table = pose_table(track(), "fintrack_scorer")
    if h5:
        table.to_hdf(paths["h5"], key="df_with_missing", format="table", mode="w")
    if csv:
        table.to_csv(paths["csv"])
    if fps is not None:
        paths["json"].write_text(json.dumps({"fps": fps}), encoding="utf-8")
    return paths["h5"]


def dlc_table(scorer="DLC_resnet50_demo", drop=(), reverse=True) -> pd.DataFrame:
    """A DeepLabCut single-animal table with the same values as track(), bodyparts optionally in reverse order."""
    table = pose_table(track(), scorer)
    order = list(reversed(KEYPOINTS)) if reverse else list(KEYPOINTS)
    cols = [c for bp in order if bp not in drop for c in table.columns if c[1] == bp]
    return table[cols]


def write_dlc(path: Path, **kw) -> Path:
    table = dlc_table(**kw)
    if path.suffix == ".h5":
        table.to_hdf(path, key="df_with_missing", format="table", mode="w")
    else:
        table.to_csv(path)
    return path


def add_video(project: Project, folder: Path, name: str, fps: float = 40.0) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    return project.add_videos([write_avi(folder / name, n=T, fps=fps)])[0]


def add_run(project: Project, date: str, output_dir: Path, results: dict[str, bool]) -> None:
    """results: video_id -> ok. Mirrors the record the run panel writes."""
    videos = [str(project.video(v).path) for v in results]
    project.add_run({
        "date": date,
        "model": "m",
        "output_dir": str(output_dir),
        "videos": videos,
        "status": "done",
        "error": None,
        "results": [{"video": str(project.video(v).path), "ok": ok, "error": None if ok else "boom"}
                    for v, ok in results.items()],
        "settings": {},
    })


def project_with_history(tmp_path: Path):
    """Videos fishA, fishB, fishC. Run OLD (A ok, B failed; fps 20 in json), run NEW (A ok; fps 30 in json),
    run NEWEST_FAILED (A failed). C never ran. Output files for A exist in both successful runs.
    Returns (project, ids, dirs) with ids = {"A","B","C"} -> video_id and dirs = {OLD: dir, NEW: dir}."""
    project = Project.create(tmp_path / "proj")
    vids = tmp_path / "vids"
    ids = {k: add_video(project, vids, f"fish{k}.avi") for k in "ABC"}
    dirs = {OLD: tmp_path / "out_old", NEW: tmp_path / "out_new"}
    write_fintrack_output(dirs[OLD], "fishA.avi", fps=20.0)
    write_fintrack_output(dirs[NEW], "fishA.avi", fps=30.0)
    add_run(project, OLD, dirs[OLD], {ids["A"]: True, ids["B"]: False})
    add_run(project, NEW, dirs[NEW], {ids["A"]: True})
    add_run(project, NEWEST_FAILED, tmp_path / "out_failed", {ids["A"]: False})
    return project, ids, dirs
