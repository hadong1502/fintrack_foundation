"""Shared test setup: headless Qt and the test markers used across fintrack's suite."""

from __future__ import annotations

import os

# Qt widgets must run without a display (CI, lab PCs over remote sessions).
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def pytest_configure(config):
    config.addinivalue_line("markers", "model: needs the base model package")
    config.addinivalue_line("markers", "gpu: needs a CUDA GPU")
    config.addinivalue_line("markers", "slow: takes more than a few seconds")
