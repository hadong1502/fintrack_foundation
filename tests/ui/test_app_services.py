"""Inner-loop tests: app start-up survives a failing model library or device check (#5)."""

from __future__ import annotations

import fintrack.app as app_module
from fintrack.core import DeviceInfo


def test_services_return_library_and_device(monkeypatch, tmp_path):
    monkeypatch.setattr("fintrack.core.ModelLibrary", lambda: "LIB")
    monkeypatch.setattr("fintrack.core.select_device", lambda *a, **k: DeviceInfo("cpu", "CPU"))
    library, device, problems = app_module._services()
    assert (library, device.description, problems) == ("LIB", "CPU", [])


def test_services_survive_device_failure(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no torch")

    monkeypatch.setattr("fintrack.core.select_device", boom)
    library, device, problems = app_module._services()
    assert device is None and any("no torch" in p for p in problems)


def test_services_survive_library_failure(monkeypatch):
    def boom(*a, **k):
        raise OSError("read-only home")

    monkeypatch.setattr("fintrack.core.ModelLibrary", boom)
    library, device, problems = app_module._services()
    assert library is None and any("read-only home" in p for p in problems)
