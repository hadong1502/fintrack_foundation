"""Acceptance tests for the model package format and library (#5, #1 user stories 7-13).

A model package is a folder (or .zip of it) with weights, a config and a manifest; the library keeps the packages on
this PC, one default, and a read-only base model.
"""

from __future__ import annotations

import dataclasses
import json
import os
import stat
import zipfile
from pathlib import Path

import pytest

from fintrack.core import (
    BASE_MODEL_NAME,
    KEYPOINTS,
    MODEL_MANIFEST,
    ModelError,
    ModelInfo,
    ModelLibrary,
    ReadOnlyModelError,
    default_library_path,
    read_model_info,
    write_model_package,
)


@pytest.fixture(autouse=True)
def _clear_read_only(tmp_path):
    # Base packages are imported read-only; let pytest delete them afterwards (Windows refuses read-only files).
    yield
    for dirpath, dirnames, filenames in os.walk(tmp_path):
        for entry in dirnames + filenames:
            try:
                os.chmod(os.path.join(dirpath, entry), stat.S_IWRITE | stat.S_IREAD)
            except OSError:
                pass


def _dummy_files(directory: Path, weights: bytes = b"weights-bytes") -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    weights_file = directory / "src_weights.bin"
    config_file = directory / "src_config.txt"
    weights_file.write_bytes(weights)
    config_file.write_bytes(b"method: dummy\n")
    return weights_file, config_file


def _package(tmp_path: Path, name: str, *, weights: bytes = b"weights-bytes", folder: str | None = None, **kwargs):
    """Build a package folder with write_model_package; returns its path."""
    weights_file, config_file = _dummy_files(tmp_path / f"src_{folder or name}", weights)
    dest = tmp_path / "pkgs" / (folder or name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_model_package(dest, name=name, weights=weights_file, config=config_file, **kwargs)
    return dest


def _manifest(name: str) -> dict:
    return {
        "format_version": 1, "name": name, "parent": None, "created": "2026-01-01T00:00:00",
        "keypoints": list(KEYPOINTS), "training_data": "", "settings": {}, "heldout_error_px": None,
        "is_base": False, "weights": "weights.pt", "config": "pytorch_config.yaml", "replay": None,
    }


def _zip_at_root(tmp_path: Path, name: str, extra_members: dict[str, bytes] | None = None) -> Path:
    """A zip with the package files at the zip root, built by hand."""
    zip_path = tmp_path / f"{name}.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(MODEL_MANIFEST, json.dumps(_manifest(name)))
        zf.writestr("weights.pt", b"weights-bytes")
        zf.writestr("pytorch_config.yaml", b"method: dummy\n")
        for member, data in (extra_members or {}).items():
            zf.writestr(member, data)
    return zip_path


def test_write_and_read_package_roundtrip(tmp_path):
    weights_file, config_file = _dummy_files(tmp_path / "src")
    dest = tmp_path / "pkg"
    write_model_package(
        dest, name="fish-v2", weights=weights_file, config=config_file, parent="zf_foundation_s4",
        created="2026-03-04T05:06:07", training_data="40 labeled frames", settings={"epochs": 5},
        heldout_error_px=2.5, is_base=False,
    )
    assert read_model_info(dest) == ModelInfo(
        name="fish-v2", path=dest, keypoints=tuple(KEYPOINTS), parent="zf_foundation_s4",
        created="2026-03-04T05:06:07", training_data="40 labeled frames", settings={"epochs": 5},
        heldout_error_px=2.5, is_base=False,
    )


def test_package_with_other_keypoints_rejected(tmp_path):
    weights_file, config_file = _dummy_files(tmp_path / "src")
    dest = tmp_path / "pkg"
    with pytest.raises(ModelError):
        # Rejected either when writing or when reading back; both are part of the same promise.
        write_model_package(dest, name="odd", weights=weights_file, config=config_file, keypoints=("a", "b"))
        read_model_info(dest)


def test_import_folder_lists_model(tmp_path):
    lib = ModelLibrary(tmp_path / "lib")
    lib.import_package(_package(tmp_path, "m1"))
    assert [m.name for m in lib.list()] == ["m1"]


def test_export_then_import_gives_identical_record(tmp_path):
    lib = ModelLibrary(tmp_path / "lib")
    a = lib.import_package(_package(
        tmp_path, "m1", created="2026-02-02T02:02:02", training_data="td", settings={"k": 1}, heldout_error_px=1.5,
        parent=BASE_MODEL_NAME,
    ))
    out = tmp_path / "out"
    out.mkdir()
    zip_path = lib.export_package("m1", out)
    b = ModelLibrary(tmp_path / "lib2").import_package(zip_path)
    assert dataclasses.replace(a, path=None) == dataclasses.replace(b, path=None)


def test_import_zip_with_files_at_root(tmp_path):
    lib = ModelLibrary(tmp_path / "lib")
    lib.import_package(_zip_at_root(tmp_path, "zipped"))
    assert [m.name for m in lib.list()] == ["zipped"]


def test_import_existing_name_raises_and_keeps_original(tmp_path):
    lib = ModelLibrary(tmp_path / "lib")
    lib.import_package(_package(tmp_path, "m1", weights=b"original", folder="first"))
    other = _package(tmp_path, "m1", weights=b"different", folder="second")
    with pytest.raises(ModelError):
        lib.import_package(other)
    assert (lib.get("m1").path / "weights.pt").read_bytes() == b"original"


def test_zip_with_path_traversal_rejected(tmp_path):
    lib = ModelLibrary(tmp_path / "lib")
    zip_path = _zip_at_root(tmp_path, "evil", {"../evil.txt": b"gotcha"})
    with pytest.raises(ModelError):
        lib.import_package(zip_path)
    assert not (tmp_path / "evil.txt").exists()


def test_import_missing_weights_leaves_no_folder(tmp_path):
    lib = ModelLibrary(tmp_path / "lib")
    pkg = _package(tmp_path, "m1")
    os.remove(pkg / "weights.pt")
    with pytest.raises(ModelError):
        lib.import_package(pkg)
    assert "m1" not in (os.listdir(lib.root) if lib.root.exists() else [])


def test_set_default_and_default(tmp_path):
    lib = ModelLibrary(tmp_path / "lib")
    lib.import_package(_package(tmp_path, "m1"))
    lib.set_default("m1")
    assert lib.default().name == "m1"


def test_default_falls_back_to_base(tmp_path):
    lib = ModelLibrary(tmp_path / "lib")
    lib.import_package(_package(tmp_path, BASE_MODEL_NAME, is_base=True))
    assert lib.default().name == BASE_MODEL_NAME


def test_set_default_unknown_raises(tmp_path):
    lib = ModelLibrary(tmp_path / "lib")
    with pytest.raises(ModelError):
        lib.set_default("nope")


def test_remove_base_raises_read_only_error(tmp_path):
    lib = ModelLibrary(tmp_path / "lib")
    lib.import_package(_package(tmp_path, BASE_MODEL_NAME, is_base=True))
    with pytest.raises(ReadOnlyModelError):
        lib.remove(BASE_MODEL_NAME)
    assert [m.name for m in lib.list()] == [BASE_MODEL_NAME]


def test_removing_default_clears_default(tmp_path):
    lib = ModelLibrary(tmp_path / "lib")
    lib.import_package(_package(tmp_path, BASE_MODEL_NAME, is_base=True))
    lib.import_package(_package(tmp_path, "mine"))
    lib.set_default("mine")
    lib.remove("mine")
    default = lib.default()
    assert default is None or default.name == BASE_MODEL_NAME


def test_register_rejects_base_manifest(tmp_path):
    lib = ModelLibrary(tmp_path / "lib")
    with pytest.raises(ModelError):
        lib.register(_package(tmp_path, "sneaky", is_base=True))


def test_replay_set_only_for_package_with_replay(tmp_path):
    lib = ModelLibrary(tmp_path / "lib")
    replay = tmp_path / "replay_src"
    replay.mkdir()
    (replay / "labels.csv").write_text("x")
    lib.import_package(_package(tmp_path, "with_replay", replay_dir=replay))
    lib.import_package(_package(tmp_path, "without_replay"))
    assert (lib.replay_set("with_replay"), lib.replay_set("without_replay")) == (
        lib.root / "with_replay" / "replay",
        None,
    )


def test_default_library_path_honours_env(tmp_path, monkeypatch):
    env = tmp_path / "custom_library"
    monkeypatch.setenv("FINTRACK_MODEL_LIBRARY", str(env))
    assert default_library_path() == Path(env)


def test_list_puts_base_first(tmp_path):
    lib = ModelLibrary(tmp_path / "lib")
    lib.import_package(_package(tmp_path, "alpha", created="2025-01-01T00:00:00"))
    lib.import_package(_package(tmp_path, "zeta", created="2020-01-01T00:00:00"))
    lib.import_package(_package(tmp_path, BASE_MODEL_NAME, is_base=True, created="2030-01-01T00:00:00"))
    assert [m.name for m in lib.list()] == [BASE_MODEL_NAME, "zeta", "alpha"]
