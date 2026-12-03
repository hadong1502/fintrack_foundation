"""The full base training set is found in the fintrack checkout's data/ folder when the base model's recorded project
is not on this computer (people who clone fintrack and extract the downloaded zip into it)."""

from __future__ import annotations

from finetune_fakes import fake_dlc_project, make_library

from fintrack.core import finetune_data
from fintrack.core.finetune_data import default_full_set_dir, full_set_status


def test_recorded_project_is_used_when_it_exists(tmp_path, monkeypatch):
    recorded = fake_dlc_project(tmp_path / "lab" / "proj-2026")
    fake_dlc_project(tmp_path / "checkout" / "data" / "proj-2026")
    monkeypatch.setattr(finetune_data, "CHECKOUT_DATA_DIR", tmp_path / "checkout" / "data")
    assert default_full_set_dir(make_library(tmp_path, source_project=recorded)) == recorded


def test_checkout_data_folder_is_used_when_the_recorded_project_is_missing(tmp_path, monkeypatch):
    local = fake_dlc_project(tmp_path / "checkout" / "data" / "proj-2026")
    monkeypatch.setattr(finetune_data, "CHECKOUT_DATA_DIR", tmp_path / "checkout" / "data")
    library = make_library(tmp_path, source_project=tmp_path / "elsewhere" / "proj-2026")
    assert default_full_set_dir(library) == local
    assert full_set_status(default_full_set_dir(library))[1] == ""


def test_windows_style_recorded_path_is_matched_by_folder_name(tmp_path, monkeypatch):
    local = fake_dlc_project(tmp_path / "checkout" / "data" / "proj-2026")
    monkeypatch.setattr(finetune_data, "CHECKOUT_DATA_DIR", tmp_path / "checkout" / "data")
    library = make_library(tmp_path, source_project="Z:\\lab\\dlc\\proj-2026")
    assert default_full_set_dir(library) == local


def test_recorded_path_is_kept_when_neither_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(finetune_data, "CHECKOUT_DATA_DIR", tmp_path / "checkout" / "data")
    missing = tmp_path / "elsewhere" / "proj-2026"
    library = make_library(tmp_path, source_project=missing)
    assert default_full_set_dir(library) == missing  # so the status still says which folder was not found


def test_checkout_data_dir_is_the_repository_data_folder():
    assert finetune_data.CHECKOUT_DATA_DIR.name == "data"
    assert (finetune_data.CHECKOUT_DATA_DIR.parent / "src" / "fintrack" / "core" / "finetune_data.py").is_file()
