"""Acceptance test for the annotation run with the real base model (#1 ticket #12, task 2)."""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import cv2
import numpy as np
import pandas as pd
import pytest
from synthetic import write_avi_frames

from fintrack.core import KEYPOINTS, AdjustmentRecipe, AnnotationSettings, annotate_videos, read_model_info

pytestmark = [pytest.mark.model, pytest.mark.slow]

N_FRAMES = 4


def _read_gray(path) -> np.ndarray:
    # np.fromfile + imdecode: cv2.imread cannot open non-ASCII paths on Windows.
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    assert img is not None, f"cannot decode {path}"
    return img


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def test_real_model_annotation_matches_labels(tmp_path, base_package_dir):
    replay = base_package_dir / "replay"
    index = pd.read_csv(replay / "replay_index.csv").sort_values(["folder", "image"])
    folder = index.iloc[0]["folder"]  # one replay folder, so all frames have the same size
    rows = index[index["folder"] == folder].head(N_FRAMES)
    table = pd.read_hdf(replay / "labeled-data" / folder / "CollectedData_fintrack.h5")
    scorer = table.columns.get_level_values("scorer")[0]
    frames, labels = [], []
    for row in rows.itertuples():
        frames.append(_read_gray(replay / "labeled-data" / folder / row.image))
        values = table.loc[("labeled-data", row.folder, row.image)]
        labels.append([[values[(scorer, k, "x")], values[(scorer, k, "y")]] for k in KEYPOINTS])
    labels = np.array(labels, dtype=float)
    video = write_avi_frames(tmp_path / "clip.avi", frames)

    out = tmp_path / "out"
    annotate_videos(
        [(video, AdjustmentRecipe())],
        read_model_info(base_package_dir),
        out,
        AnnotationSettings(tail_chain=True),
        device=_device(),
    )
    df = pd.read_hdf(out / "clip_fintrack.h5", "df_with_missing")
    pred = df.to_numpy(float).reshape(len(frames), len(KEYPOINTS), 3)[:, :, :2]
    err = np.linalg.norm(pred - labels, axis=-1)
    # The replay frames are training frames of the base model: median error is small (8 px = loose bound).
    assert np.median(err[~np.isnan(labels).any(axis=-1)]) < 8
