"""Inner-loop tests for the model library: unsafe zip members, odd inputs."""

from __future__ import annotations

import json
import os
import zipfile

import pytest

from fintrack.core import KEYPOINTS, MODEL_MANIFEST, ModelError, ModelLibrary, read_model_info, write_model_package


def _zip(tmp_path, extra):
    manifest = {
        "format_version": 1, "name": "z", "parent": None, "created": "", "keypoints": list(KEYPOINTS),
        "training_data": "", "settings": {}, "heldout_error_px": None, "is_base": False,
        "weights": "weights.pt", "config": "pytorch_config.yaml", "replay": None,
    }
    p = tmp_path / "z.zip"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr(MODEL_MANIFEST, json.dumps(manifest))
        zf.writestr("weights.pt", b"w")
        zf.writestr("pytorch_config.yaml", b"c")
        for k in extra:
            zf.writestr(k, b"x")
    return p


def _pkg(tmp_path, name="m"):
    w = tmp_path / "w"
    w.write_bytes(b"w")
    return write_model_package(tmp_path / f"p_{name}", name=name, weights=w, config=w).path


@pytest.mark.parametrize("member", ["/abs.txt", "C:/abs.txt", "C:evil.txt", "sub/../../evil.txt"])
def test_unsafe_zip_members_rejected_and_nothing_left(tmp_path, member):
    lib = ModelLibrary(tmp_path / "lib")
    with pytest.raises(ModelError):
        lib.import_package(_zip(tmp_path, [member]))
    assert os.listdir(lib.root) == []


def test_bad_zip_leaves_nothing(tmp_path):
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"not a zip")
    lib = ModelLibrary(tmp_path / "lib")
    with pytest.raises(ModelError):
        lib.import_package(bad)
    assert os.listdir(lib.root) == []


def test_invalid_name_rejected(tmp_path):
    w = tmp_path / "w"
    w.write_bytes(b"w")
    with pytest.raises(ModelError):
        write_model_package(tmp_path / "p", name="../x", weights=w, config=w)


def test_newer_format_rejected(tmp_path):
    pkg = _pkg(tmp_path)
    m = json.loads((pkg / MODEL_MANIFEST).read_text())
    m["format_version"] = 2
    (pkg / MODEL_MANIFEST).write_text(json.dumps(m))
    with pytest.raises(ModelError):
        read_model_info(pkg)


def test_export_to_zip_path_has_top_level_folder(tmp_path):
    lib = ModelLibrary(tmp_path / "lib")
    lib.import_package(_pkg(tmp_path))
    out = lib.export_package("m", tmp_path / "x" / "out.zip")
    assert out.name == "out.zip"
    assert all(n.startswith("m/") for n in zipfile.ZipFile(out).namelist())


def test_zip_with_one_top_level_folder_imports(tmp_path):
    lib = ModelLibrary(tmp_path / "lib")
    lib.import_package(_pkg(tmp_path))
    z = lib.export_package("m", tmp_path)
    lib2 = ModelLibrary(tmp_path / "lib2")
    lib2.import_package(z)
    assert [m.name for m in lib2.list()] == ["m"]


def test_removed_non_default_keeps_default(tmp_path):
    lib = ModelLibrary(tmp_path / "lib")
    lib.import_package(_pkg(tmp_path, "a"))
    lib.import_package(_pkg(tmp_path, "b"))
    lib.set_default("a")
    lib.remove("b")
    assert lib.default().name == "a"


def _edit_manifest(pkg, **changes):
    m = json.loads((pkg / MODEL_MANIFEST).read_text())
    m.update(changes)
    (pkg / MODEL_MANIFEST).write_text(json.dumps(m))


@pytest.mark.parametrize(
    "field,value",
    [("created", 5), ("training_data", 1), ("parent", 3), ("is_base", "false"), ("settings", [1]),
     ("heldout_error_px", "x"), ("name", 7), ("keypoints", [1, 2])],
)
def test_read_model_info_rejects_wrong_typed_field(tmp_path, field, value):
    pkg = _pkg(tmp_path)
    _edit_manifest(pkg, **{field: value})
    with pytest.raises(ModelError):
        read_model_info(pkg)


def test_one_wrong_typed_package_does_not_break_list(tmp_path):
    lib = ModelLibrary(tmp_path / "lib")
    lib.import_package(_pkg(tmp_path, "good"))
    bad = _pkg(tmp_path, "bad")
    lib.import_package(bad)
    _edit_manifest(lib.root / "bad", created=5)
    assert [m.name for m in lib.list()] == ["good"]
    assert lib.get("good").name == "good"
