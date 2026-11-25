"""Acceptance tests for device selection (#5, #1 user stories 7 and 66): CUDA if available, else CPU, reported."""

from __future__ import annotations

import pytest
import torch

from fintrack.core import DeviceInfo, select_device


def _set_cuda(monkeypatch, available: bool, name: str = "Fake GPU") -> None:
    # The CUDA runtime is the hardware boundary; the machine running the tests may or may not have a GPU.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index=None: name)


def test_cuda_chosen_when_available(monkeypatch):
    _set_cuda(monkeypatch, True)
    assert select_device() == DeviceInfo("cuda:0", "GPU: Fake GPU")


def test_cpu_when_no_cuda(monkeypatch):
    _set_cuda(monkeypatch, False)
    assert select_device() == DeviceInfo("cpu", "CPU (no CUDA GPU found)")


def test_cpu_requested_explicitly(monkeypatch):
    _set_cuda(monkeypatch, True)
    assert select_device("cpu").device == "cpu"


def test_cuda_requested_but_unavailable_falls_back_to_cpu(monkeypatch):
    _set_cuda(monkeypatch, False)
    assert select_device("cuda").description == "CPU (CUDA requested but not available)"


def test_unknown_device_raises_value_error(monkeypatch):
    _set_cuda(monkeypatch, True)
    with pytest.raises(ValueError):
        select_device("tpu")
