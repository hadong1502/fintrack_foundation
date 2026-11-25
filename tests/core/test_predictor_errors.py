"""Acceptance tests for Predictor failure modes (#1 ticket #6): broken packages, bad frames, no frames."""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import numpy as np
import pytest

from fintrack.core import ModelError, Predictor, write_model_package

_MINIMAL_CONFIG = "method: bu\nmodel: {}\n"


def test_unloadable_weights_raise_model_error(tmp_path, base_package_dir_or_none):
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"0123456789")  # 10 bytes, not a checkpoint
    config = tmp_path / "pytorch_config.yaml"
    if base_package_dir_or_none is not None:
        config.write_bytes((base_package_dir_or_none / "pytorch_config.yaml").read_bytes())
    else:
        config.write_text(_MINIMAL_CONFIG)
    info = write_model_package(tmp_path / "pkg", name="broken", weights=weights, config=config)
    with pytest.raises(ModelError):
        Predictor(info, "cpu")


@pytest.mark.model
def test_rejects_color_frames(base_info):
    with pytest.raises(ValueError):
        Predictor(base_info, "cpu").predict([np.zeros((480, 640, 3), dtype=np.uint8)])


@pytest.mark.model
def test_empty_frame_list_returns_empty(base_info):
    assert Predictor(base_info, "cpu").predict([]) == []


def test_non_identity_preprocessing_raises_model_error():
    from types import SimpleNamespace

    from fintrack.core import ModelError, Predictor

    p = object.__new__(Predictor)
    p.batch_size = 1
    p.model = SimpleNamespace(name="m")
    p._preprocessor = lambda img, ctx: (img, {"offsets": (0, 0), "scales": (2.0, 2.0)})
    with pytest.raises(ModelError, match="preprocess"):
        p.predict([np.zeros((16, 16), np.uint8)])
