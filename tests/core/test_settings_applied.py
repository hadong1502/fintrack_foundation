"""Saved settings are applied: default filters for projects, the device for start-up (#14)."""

from __future__ import annotations

import fintrack.app as app_module
from fintrack.core import (
    AnnotationSettings,
    AppSettings,
    DeviceInfo,
    FilterSettings,
    Project,
    save_settings,
)

SAVED = AnnotationSettings(
    tail_chain=False,
    filters=FilterSettings(likelihood_cutoff=0.3, cutoff_action="remove", max_speed=40.0, max_gap=3),
)
OWN = AnnotationSettings(tail_chain=True, filters=FilterSettings(likelihood_cutoff=0.9, max_gap=0))


def test_project_without_own_settings_uses_saved_defaults(tmp_path):
    save_settings(AppSettings(default_annotation=SAVED))
    project = Project.create(tmp_path / "p")
    got = project.annotation_settings()
    assert (got.tail_chain, got.filters) == (SAVED.tail_chain, SAVED.filters)


def test_saved_defaults_do_not_switch_on_outputs(tmp_path):
    save_settings(AppSettings(default_annotation=AnnotationSettings(labeled_video=True, quality_report=True)))
    got = Project.create(tmp_path / "p").annotation_settings()
    assert (got.labeled_video, got.quality_report) == (False, False)


def test_defaults_are_read_when_asked_not_when_the_project_is_created(tmp_path):
    project = Project.create(tmp_path / "p")
    save_settings(AppSettings(default_annotation=SAVED))
    assert project.annotation_settings().filters == SAVED.filters


def test_projects_own_settings_win(tmp_path):
    project = Project.create(tmp_path / "p")
    project.set_annotation_settings(OWN)
    save_settings(AppSettings(default_annotation=SAVED))
    assert project.annotation_settings() == OWN


def test_projects_own_settings_win_after_reopen(tmp_path):
    project = Project.create(tmp_path / "p")
    project.set_annotation_settings(OWN)
    save_settings(AppSettings(default_annotation=SAVED))
    assert Project.open(tmp_path / "p").annotation_settings() == OWN


def _spy_select_device(monkeypatch):
    calls = []

    def fake(*args, **kwargs):
        calls.append((args, kwargs))
        return DeviceInfo("cpu", "CPU")

    monkeypatch.setattr("fintrack.core.select_device", fake)
    monkeypatch.setattr("fintrack.core.ModelLibrary", lambda: "LIB")
    return calls


def _preference(calls):
    (args, kwargs), = calls
    return args[0] if args else kwargs.get("preferred")


def test_services_pass_saved_device_to_select_device(monkeypatch):
    calls = _spy_select_device(monkeypatch)
    save_settings(AppSettings(device="cpu"))
    app_module._services()
    assert _preference(calls) == "cpu"


def test_services_pass_cuda_index_to_select_device(monkeypatch):
    calls = _spy_select_device(monkeypatch)
    save_settings(AppSettings(device="cuda:1"))
    app_module._services()
    assert _preference(calls) == "cuda:1"


def test_services_pass_none_for_automatic_device(monkeypatch):
    calls = _spy_select_device(monkeypatch)
    app_module._services()  # no settings file: defaults, device "auto"
    assert _preference(calls) is None
