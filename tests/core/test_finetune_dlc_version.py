"""Fine-tuning with the wrong DeepLabCut gives a readable error, not a raw ModuleNotFoundError (ticket #14)."""

from __future__ import annotations

import sys
from importlib import metadata

import pytest

from fintrack.core import ModelError, finetune_dlc

_TRAIN_MODULE = "deeplabcut.pose_estimation_pytorch.apis.train"


def _train_without_the_dlc_train_api(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, _TRAIN_MODULE, None)  # makes `import` of it fail like a different DLC release
    return finetune_dlc.train(tmp_path / "config.yaml", "cpu", lambda *a: None, lambda *a: None)


def test_missing_train_api_raises_model_error(monkeypatch, tmp_path):
    with pytest.raises(ModelError):
        _train_without_the_dlc_train_api(monkeypatch, tmp_path)


def test_message_names_the_required_version(monkeypatch, tmp_path):
    with pytest.raises(ModelError, match=r"Fine-tuning needs DeepLabCut 3\.0\.0rc3"):
        _train_without_the_dlc_train_api(monkeypatch, tmp_path)


def test_message_names_the_installed_version(monkeypatch, tmp_path):
    try:
        installed = metadata.version("deeplabcut")
    except metadata.PackageNotFoundError:
        pytest.skip("deeplabcut is not installed here")
    with pytest.raises(ModelError, match=rf"this environment has {installed.replace('.', r'[.]')}"):
        _train_without_the_dlc_train_api(monkeypatch, tmp_path)
