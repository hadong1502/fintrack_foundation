"""Acceptance tests for per-user application settings (ticket #14; #1: settings stored per user and applied).

The autouse fixture in tests/conftest.py points FINTRACK_SETTINGS at a file under tmp_path, so nothing here can
touch the real settings file.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from fintrack.core import (
    DEFAULT_FILTERS,
    AnnotationSettings,
    AppSettings,
    FilterSettings,
    load_settings,
    save_settings,
    settings_path,
)

CUSTOM = AppSettings(
    device="cuda:1",
    full_set_dir="C:/lab/zf_foundation",
    default_annotation=AnnotationSettings(
        tail_chain=False,
        filters=FilterSettings(likelihood_cutoff=0.4, cutoff_action="remove", max_speed=30.0, max_gap=2),
    ),
)


def _write(text: str) -> Path:
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# --- defaults -------------------------------------------------------------------------------------------------

def test_field_defaults_characterization():
    # Characterization: the dataclass fields are real in the stub, so this passes before the implementation.
    s = AppSettings()
    assert (s.device, s.full_set_dir, s.default_annotation) == ("auto", None, AnnotationSettings(filters=DEFAULT_FILTERS))


def test_missing_file_loads_defaults():
    assert load_settings() == AppSettings()


def test_empty_object_loads_defaults():
    _write("{}")
    assert load_settings() == AppSettings()


@pytest.mark.parametrize("text", ["", "not json {", "[1, 2, 3]", "null", '"text"'])
def test_corrupt_file_loads_defaults(text):
    _write(text)
    assert load_settings() == AppSettings()


def test_unknown_keys_are_ignored():
    _write(json.dumps({"device": "cpu", "bogus": 1}))
    assert load_settings() == AppSettings(device="cpu")


def test_missing_keys_take_defaults():
    _write(json.dumps({"full_set_dir": "D:/set"}))
    assert load_settings() == AppSettings(full_set_dir="D:/set")


def test_invalid_device_falls_back_to_auto():
    _write(json.dumps({"device": "tpu", "full_set_dir": "D:/set"}))
    assert load_settings() == AppSettings(device="auto", full_set_dir="D:/set")


def test_invalid_full_set_dir_falls_back_to_none():
    _write(json.dumps({"device": "cpu", "full_set_dir": 5}))
    assert load_settings() == AppSettings(device="cpu", full_set_dir=None)


def test_invalid_default_annotation_falls_back_to_default():
    _write(json.dumps({"device": "cpu", "default_annotation": "nonsense"}))
    assert load_settings() == AppSettings(device="cpu")


def test_out_of_range_filters_fall_back_to_default():
    bad = {"tail_chain": True, "filters": {"likelihood_cutoff": 7.0}}
    _write(json.dumps({"device": "cpu", "default_annotation": bad}))
    assert load_settings().default_annotation == AnnotationSettings(filters=DEFAULT_FILTERS)


# --- round trip -----------------------------------------------------------------------------------------------

def test_save_then_load_round_trips():
    save_settings(CUSTOM)
    assert load_settings() == CUSTOM


def test_to_dict_from_dict_round_trips():
    assert AppSettings.from_dict(CUSTOM.to_dict()) == CUSTOM


def test_to_dict_is_json_ready():
    assert json.loads(json.dumps(CUSTOM.to_dict())) == CUSTOM.to_dict()


def test_from_dict_missing_keys_take_defaults():
    assert AppSettings.from_dict({}) == AppSettings()


def test_from_dict_ignores_unknown_keys():
    assert AppSettings.from_dict({"device": "cpu", "bogus": [1]}) == AppSettings(device="cpu")


def test_save_overwrites_earlier_settings():
    save_settings(CUSTOM)
    save_settings(AppSettings(device="cpu"))
    assert load_settings() == AppSettings(device="cpu")


# --- file location and atomic save ----------------------------------------------------------------------------

def test_path_comes_from_env(tmp_path, monkeypatch):
    target = tmp_path / "elsewhere" / "s.json"
    monkeypatch.setenv("FINTRACK_SETTINGS", str(target))
    assert settings_path() == target


@pytest.mark.skipif(sys.platform != "win32", reason="LOCALAPPDATA is the Windows base folder")
def test_default_path_is_under_localappdata(tmp_path, monkeypatch):
    monkeypatch.delenv("FINTRACK_SETTINGS")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    assert settings_path() == tmp_path / "local" / "fintrack" / "settings.json"


def test_save_creates_the_folder_and_file(tmp_path, monkeypatch):
    target = tmp_path / "new" / "deeper" / "settings.json"
    monkeypatch.setenv("FINTRACK_SETTINGS", str(target))
    save_settings(CUSTOM)
    assert target.is_file()


def test_save_writes_json_to_the_env_path():
    save_settings(CUSTOM)
    assert json.loads(settings_path().read_text(encoding="utf-8")) == CUSTOM.to_dict()


def test_save_leaves_no_temporary_files():
    save_settings(CUSTOM)
    save_settings(AppSettings())
    assert [p.name for p in settings_path().parent.iterdir()] == [settings_path().name]


def test_save_replaces_the_file_atomically(monkeypatch):
    real = os.replace
    calls = []

    def spy(src, dst):
        calls.append((Path(src), Path(dst)))
        return real(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    save_settings(CUSTOM)
    assert [dst for _src, dst in calls] == [settings_path()] and calls[0][0] != settings_path()


def test_failed_replace_keeps_the_old_file(monkeypatch):
    save_settings(CUSTOM)
    before = settings_path().read_text(encoding="utf-8")

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    try:
        save_settings(AppSettings(device="cpu"))
    except OSError:
        pass
    assert settings_path().read_text(encoding="utf-8") == before


# --- device preference ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("device, expected", [("auto", None), ("cpu", "cpu"), ("cuda", "cuda"), ("cuda:1", "cuda:1")])
def test_device_preference(device, expected):
    assert AppSettings(device=device).device_preference() == expected
