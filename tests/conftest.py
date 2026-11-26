"""Shared test setup: headless Qt, the test markers used across fintrack's suite, and the base model package fixtures."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

# Qt widgets must run without a display (CI, lab PCs over remote sessions).
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def pytest_configure(config):
    config.addinivalue_line("markers", "model: needs the base model package")
    config.addinivalue_line("markers", "gpu: needs a CUDA GPU")
    config.addinivalue_line("markers", "slow: takes more than a few seconds")


def _base_package_dir() -> Path | None:
    """Env FINTRACK_BASE_PACKAGE, else <repo root>/models/base/zf_foundation_s4; None if neither exists."""
    candidates = []
    env = os.environ.get("FINTRACK_BASE_PACKAGE")
    if env:
        candidates.append(Path(env))
    candidates.append(Path(__file__).resolve().parents[1] / "models" / "base" / "zf_foundation_s4")
    for path in candidates:
        if (path / "fintrack_model.json").is_file():
            return path
    return None


@pytest.fixture(scope="session")
def base_package_dir_or_none() -> Path | None:
    """The base package folder, or None when absent (for tests that only borrow its config)."""
    return _base_package_dir()


@pytest.fixture(scope="session")
def base_package_dir(base_package_dir_or_none) -> Path:
    if base_package_dir_or_none is None:
        pytest.skip("base model package not found (set FINTRACK_BASE_PACKAGE)")
    return base_package_dir_or_none


@pytest.fixture(scope="module")
def base_info(base_package_dir):
    from fintrack.core import read_model_info

    return read_model_info(base_package_dir)


@pytest.fixture(autouse=True)
def _no_blocking_close_dialog(monkeypatch):
    """MainWindow asks before closing over a running job; a modal box would hang a headless test, so the default
    answer here is Yes. Tests of the question itself set `window.confirm_close`."""
    try:
        from fintrack.ui.main_window import MainWindow
    except Exception:  # noqa: BLE001  (core-only environments without Qt)
        return
    monkeypatch.setattr(MainWindow, "_ask_close", lambda self, message: True)


@pytest.fixture(autouse=True)
def _no_blocking_discard_dialog(monkeypatch):
    """LabelingWindow asks before closing over unsaved edits it could not write; a modal box would hang a headless
    test, so the default answer here is Yes. Tests of the question itself set `window.confirm_discard`."""
    try:
        from fintrack.ui.labeling_window import LabelingWindow
    except Exception:  # noqa: BLE001  (core-only environments without Qt)
        return
    monkeypatch.setattr(LabelingWindow, "_ask_discard", lambda self, reason: True)


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch, tmp_path):
    """Per-user settings must never read or write the real file: point FINTRACK_SETTINGS into the test's tmp_path."""
    path = tmp_path / "user_settings" / "settings.json"
    monkeypatch.setenv("FINTRACK_SETTINGS", str(path))
    return path
