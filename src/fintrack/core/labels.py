"""Label I/O in DeepLabCut CollectedData format, and label quality checks."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from fintrack.core.keypoints import KEYPOINTS
from fintrack.core.types import Pose, QCFlag

COLLECTED_DATA = "CollectedData_fintrack"  # file stem; .h5 + .csv
TAIL_LENGTH_RANGE = (1.8, 9.0)  # tail path length / head length outside -> "tail_length_outlier"
TAIL_SPACING_RANGE = (0.5, 2.0)  # tail1..tail9 segment / median segment outside -> "uneven_tail_spacing"


_EYE_LEFT, _EYE_RIGHT, _BLADDER = 0, 1, 2
_TAIL = list(range(3, 12))  # tail1..tail9
_H5_KEY = "df_with_missing"  # DeepLabCut's key for CollectedData


def eye_sides_swapped(pose: Pose) -> bool | None:
    """True when eye_left / eye_right are on the wrong sides; None when an eye or the swim bladder is not visible."""
    xy = pose.xy
    if np.isnan(xy[[_EYE_LEFT, _EYE_RIGHT, _BLADDER]]).any():
        return None
    d = (xy[_EYE_LEFT] + xy[_EYE_RIGHT]) / 2 - xy[_BLADDER]
    e = xy[_EYE_LEFT] - xy[_EYE_RIGHT]
    return bool(d[0] * e[1] - d[1] * e[0] > 0)


def image_name(frame: int) -> str:
    """f"img{frame:06d}.png"."""
    return f"img{frame:06d}.png"


def frame_from_image_name(name: str) -> int:
    """Inverse of image_name."""
    match = re.fullmatch(r"img(\d+)\.png", name)
    if match is None:
        raise ValueError(f"Not a label image name: {name!r}")
    return int(match.group(1))


def read_collected_data(path: str | os.PathLike) -> dict[str, Pose]:
    """Image name -> pose, from a CollectedData .h5 or .csv."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, header=[0, 1, 2], index_col=[0, 1, 2] if _csv_has_three_index_levels(path) else 0)
    else:
        with pd.HDFStore(path, mode="r") as store:
            keys = store.keys()
            if not keys:
                return {}
            df = store.get(_H5_KEY if f"/{_H5_KEY}" in keys else keys[0])  # other tools use other keys
    names = [str(i[-1]) if isinstance(i, tuple) else str(i).replace("\\", "/").split("/")[-1] for i in df.index]
    out: dict[str, Pose] = {}
    for name, (_, row) in zip(names, df.iterrows()):
        xy = np.full((len(KEYPOINTS), 2), np.nan)
        for k, part in enumerate(KEYPOINTS):
            for c, coord in enumerate(("x", "y")):
                col = [col for col in df.columns if col[1] == part and col[2] == coord]
                if col:
                    xy[k, c] = float(row[col[0]])
        out[name] = Pose(xy=xy, likelihood=None)
    return out


def _csv_has_three_index_levels(path: Path) -> bool:
    """DeepLabCut csv files have 3 index columns; older ones one "labeled-data/<folder>/<img>" column."""
    with open(path, encoding="utf-8") as fh:
        header = [fh.readline() for _ in range(3)]
    return header[2].split(",")[1:2] == [""]


def write_collected_data(path: str | os.PathLike, poses: Mapping[str, Pose], scorer: str = "fintrack") -> None:
    """Writes .h5 and .csv side by side, DeepLabCut single-animal CollectedData format, KEYPOINTS order."""
    if not poses:
        raise ValueError("Cannot write CollectedData without any image")
    path = Path(path)
    columns = pd.MultiIndex.from_product(
        [[scorer], KEYPOINTS, ["x", "y"]], names=["scorer", "bodyparts", "coords"]
    )
    index = pd.MultiIndex.from_tuples([("labeled-data", path.parent.name, name) for name in poses])
    data = np.array([np.asarray(p.xy, dtype=float).reshape(-1) for p in poses.values()]).reshape(len(poses), -1)
    df = pd.DataFrame(data, index=index, columns=columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    csv = path.with_suffix(".csv")
    tmp_h5, tmp_csv = (path.with_name(f".{f.name}.tmp") for f in (path, csv))
    try:
        df.to_hdf(tmp_h5, key=_H5_KEY, mode="w")
        df.to_csv(tmp_csv)
        os.replace(tmp_h5, path)
        os.replace(tmp_csv, csv)
    finally:
        tmp_h5.unlink(missing_ok=True)
        tmp_csv.unlink(missing_ok=True)


def check_labels(poses: Mapping[str, Pose], frame_size: tuple[int, int]) -> dict[str, list[QCFlag]]:
    """QC flags per image; frame_size = (width, height); every key of `poses` is in the result."""
    return {name: _check_pose(pose, frame_size) for name, pose in poses.items()}


def _check_pose(pose: Pose, frame_size: tuple[int, int]) -> list[QCFlag]:
    width, height = frame_size
    xy = pose.xy
    visible = pose.visible
    flags: list[QCFlag] = []
    if eye_sides_swapped(pose):
        flags.append(QCFlag("eyes_swapped", None, "The left and right eye look swapped; check which eye is which."))
    for k, part in enumerate(KEYPOINTS):
        if visible[k] and not (0 <= xy[k, 0] < width and 0 <= xy[k, 1] < height):
            flags.append(QCFlag("outside_frame", part, f"{part} lies outside the frame."))

    # tail segments: seg[i] joins chain point i to i + 1, chain = tail1..tail9
    chain = _TAIL
    seg = np.full(len(chain) - 1, np.nan)
    for i in range(len(chain) - 1):
        a, b = chain[i], chain[i + 1]
        if visible[a] and visible[b]:
            seg[i] = np.linalg.norm(xy[b] - xy[a])
    ok = ~np.isnan(seg)
    if ok.sum() >= 3:
        median = np.median(seg[ok])
        if median > 0:
            ratio = np.where(ok, seg / median, np.nan)
            lo, hi = TAIL_SPACING_RANGE
            bad = ok & ((ratio < lo) | (ratio > hi))
            if bad.any():
                worst = int(np.nanargmax(np.where(bad, np.abs(np.log(np.maximum(ratio, 1e-9))), -np.inf)))
                part = KEYPOINTS[chain[worst + 1]]
                flags.append(QCFlag("uneven_tail_spacing", part, f"The tail points are unevenly spaced near {part}."))

    if visible[[_EYE_LEFT, _EYE_RIGHT, _BLADDER, *_TAIL]].all():
        head = float(np.linalg.norm((xy[_EYE_LEFT] + xy[_EYE_RIGHT]) / 2 - xy[_BLADDER]))
        path_points = xy[[_BLADDER, *_TAIL]]
        tail = float(np.linalg.norm(np.diff(path_points, axis=0), axis=1).sum())
        lo, hi = TAIL_LENGTH_RANGE
        if head == 0 or not lo <= tail / head <= hi:
            flags.append(QCFlag("tail_length_outlier", None, "The tail length looks wrong compared with the head."))
    return flags
