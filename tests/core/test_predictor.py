"""Acceptance tests for Predictor (#1 ticket #6): a DeepLabCut 3 model package run on fintrack's own frames."""

from __future__ import annotations

import os

# Keep BLAS/OpenMP thread pools small before torch loads (a lab PC shares its cores).
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import cv2
import numpy as np
import pandas as pd
import pytest

from fintrack.core import Predictor

pytestmark = [pytest.mark.model, pytest.mark.slow]

N_FRAMES = 3

def _read_gray(path) -> np.ndarray:
    # np.fromfile + imdecode: cv2.imread cannot open non-ASCII paths on Windows.
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    assert img is not None, f"cannot decode {path}"
    return img

@pytest.fixture(scope="module")
def replay(base_package_dir):
    """First 3 rows of replay_index.csv (sorted by folder, image): (gray frames, labels (3, 12, 2))."""
    index = pd.read_csv(base_package_dir / "replay" / "replay_index.csv").sort_values(["folder", "image"])
    frames, labels = [], []
    for row in index.head(N_FRAMES).itertuples():
        folder = base_package_dir / "replay" / "labeled-data" / row.folder
        frames.append(_read_gray(folder / row.image))
        table = pd.read_hdf(folder / "CollectedData_fintrack.h5")
        # columns (scorer, bodyparts, coords); index ("labeled-data", folder, image)
        values = table.loc[("labeled-data", row.folder, row.image)]
        scorer = table.columns.get_level_values("scorer")[0]
        kp = list(dict.fromkeys(table.columns.get_level_values("bodyparts")))
        labels.append(np.array([[values[(scorer, k, "x")], values[(scorer, k, "y")]] for k in kp], dtype=float))
    return frames, np.stack(labels)

_CACHE: dict = {}

def _predictor(base_info):
    """One CPU Predictor shared across the module (loading is slow); built inside the test so a failure is a test failure."""
    if base_info.path not in _CACHE:
        _CACHE[base_info.path] = Predictor(base_info, "cpu")
    return _CACHE[base_info.path]

def test_loads_on_cpu(base_info):
    assert Predictor(base_info, "cpu").device.device == "cpu"

def test_pose_close_to_labels_on_replay_frames(base_info, replay):
    frames, labels = replay
    xy = np.stack([p.pose.xy for p in _predictor(base_info).predict(frames)])
    err = np.linalg.norm(xy - labels, axis=-1)
    # Replay frames are training frames of the base model: the median error must be small (8 px = loose bound).
    assert np.median(err[~np.isnan(labels).any(axis=-1)]) < 8

def test_decoding_matches_deeplabcut(base_info, replay):
    import torch
    from deeplabcut.pose_estimation_pytorch.apis.utils import get_inference_runners
    from deeplabcut.pose_estimation_pytorch.config import read_config_as_dict

    frames, _ = replay
    pkg = base_info.path
    runner, _detector = get_inference_runners(
        model_config=read_config_as_dict(pkg / "pytorch_config.yaml"),
        snapshot_path=pkg / "weights.pt",
        max_individuals=1,
        num_bodyparts=12,
        num_unique_bodyparts=0,
        device="cpu",
    )
    rgb = [np.stack([f, f, f], axis=-1) for f in frames]
    with torch.inference_mode():
        reference = runner.inference(rgb)
    ours = _predictor(base_info).predict(frames)
    for i, pred in enumerate(ours):
        # DLC's postprocessor renames the head output: {"bodyparts": (max_individuals, 12, 3)} = x, y, score.
        ref = reference[i]["bodyparts"][0, :, :3]
        # 0.01 px / 1e-4: both sides run the same float32 network on CPU; only decoding code differs.
        np.testing.assert_allclose(pred.pose.xy, ref[:, :2], atol=0.01)
        np.testing.assert_allclose(pred.pose.likelihood, ref[:, 2], atol=1e-4)

def test_offset_added_to_all_coordinates(base_info, replay):
    frame = replay[0][0]
    base = _predictor(base_info).predict([frame])[0].pose.xy
    shifted = _predictor(base_info).predict([frame], offset=(10, 20))[0].pose.xy
    np.testing.assert_allclose(shifted, base + np.array([10.0, 20.0]), atol=1e-4)

def test_scoremaps_none_by_default(base_info, replay):
    assert _predictor(base_info).predict([replay[0][0]])[0].scoremaps is None

def test_scoremaps_returned_when_asked(base_info, replay):
    sm = _predictor(base_info).predict([replay[0][0]], return_scoremaps=True)[0].scoremaps
    assert sm is not None
    assert sm.heatmaps.shape[0] == 12
    assert sm.heatmaps.min() >= 0.0 and sm.heatmaps.max() <= 1.0
    assert sm.stride == 8.0
    assert sm.locref.shape == sm.heatmaps.shape + (2,)

def test_batch_matches_single(base_info, replay):
    a, b = replay[0][0], replay[0][1]
    together = _predictor(base_info).predict([a, b])
    alone = [_predictor(base_info).predict([a])[0], _predictor(base_info).predict([b])[0]]
    for t, s in zip(together, alone):
        # 1e-3 px: batched convolutions may differ from single-image ones in float32 rounding only.
        np.testing.assert_allclose(t.pose.xy, s.pose.xy, atol=1e-3)

def test_mixed_frame_sizes_in_one_call(base_info, replay):
    a = replay[0][0]
    small = a[:400, :500]
    out = _predictor(base_info).predict([a, small])
    assert len(out) == 2
    np.testing.assert_allclose(out[1].pose.xy, _predictor(base_info).predict([small])[0].pose.xy, atol=1e-3)

def test_blank_frame_predicts_without_error(base_info):
    out = _predictor(base_info).predict([np.zeros((480, 640), dtype=np.uint8)])
    assert len(out) == 1
    assert np.isfinite(out[0].pose.xy).all()

@pytest.mark.gpu
def test_cuda_device_used(base_info, replay):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    p = Predictor(base_info, "cuda")
    assert p.device.device.startswith("cuda")
    assert len(p.predict([replay[0][0]])) == 1
