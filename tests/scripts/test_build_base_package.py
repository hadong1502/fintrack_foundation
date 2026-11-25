"""Acceptance tests for the base model package builder (#5, #1 user stories 7-13).

The builder turns the zf_foundation DeepLabCut project into the base model package: weights, config and a replay set
of training frames covering every setup. Tests use a tiny fake project (tests/fake_dlc.py).
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pandas as pd
import pytest

import build_base_package
from fake_dlc import FakeProject, make_fake_project
from fintrack.core import BASE_MODEL_NAME, KEYPOINTS, ModelError, ModelLibrary

CANONICAL_SETUPS = {"AX", "sura_236x248", "old"}


@pytest.fixture(autouse=True)
def _clear_read_only(tmp_path):
    # Imported base packages are read-only; let pytest delete them afterwards (Windows refuses read-only files).
    yield
    for dirpath, dirnames, filenames in os.walk(tmp_path):
        for entry in dirnames + filenames:
            try:
                os.chmod(os.path.join(dirpath, entry), stat.S_IWRITE | stat.S_IREAD)
            except OSError:
                pass


@pytest.fixture
def fake(tmp_path) -> FakeProject:
    return make_fake_project(tmp_path / "project")


def _build(fake: FakeProject, tmp_path: Path, **kwargs):
    out = tmp_path / "out"
    info = build_base_package.build(fake.root, out, **kwargs)
    return out, info


def _replay_dir(out: Path) -> Path:
    return out / BASE_MODEL_NAME / "replay"


def _replay_index(out: Path) -> pd.DataFrame:
    return pd.read_csv(_replay_dir(out) / "replay_index.csv")


def test_builds_package_that_imports_cleanly(fake, tmp_path):
    out, _info = _build(fake, tmp_path)
    imported = ModelLibrary(tmp_path / "lib").import_package(out / BASE_MODEL_NAME)
    assert imported.is_base


def test_replay_excludes_test_frames(fake, tmp_path):
    out, _info = _build(fake, tmp_path)
    index = _replay_index(out)
    replayed = set(zip(index["folder"], index["image"]))
    assert replayed & set(fake.test) == set()


def test_replay_covers_every_setup(fake, tmp_path):
    out, _info = _build(fake, tmp_path)
    assert set(_replay_index(out)["setup"]) == CANONICAL_SETUPS


def test_replay_size_respects_replay_n(fake, tmp_path):
    # Shares 20/20/20 of 60 -> quota max(30, 8) capped by availability 20 each = 60, trimmed largest-first to 24.
    out, _info = _build(fake, tmp_path, replay_n=24)
    assert len(_replay_index(out)) == 24


def test_replay_per_setup_quota_is_trimmed_evenly(fake, tmp_path):
    out, _info = _build(fake, tmp_path, replay_n=24)
    assert sorted(_replay_index(out)["setup"].value_counts().tolist()) == [8, 8, 8]


def test_replay_keeps_missing_keypoints_as_nan(fake, tmp_path):
    out, _info = _build(fake, tmp_path)
    index = _replay_index(out)
    folder = index.loc[index["setup"] == "old", "folder"].iloc[0]
    labels = pd.read_hdf(_replay_dir(out) / "labeled-data" / folder / "CollectedData_fintrack.h5")
    tails = labels.loc[:, [c for c in labels.columns if c[1].startswith("tail")]]
    assert tails.isna().all().all()


def test_replay_labels_use_keypoint_order(fake, tmp_path):
    out, _info = _build(fake, tmp_path)
    folder = _replay_index(out)["folder"].iloc[0]
    labels = pd.read_hdf(_replay_dir(out) / "labeled-data" / folder / "CollectedData_fintrack.h5")
    assert list(labels.columns.get_level_values("bodyparts").unique()) == list(KEYPOINTS)


def test_replay_labels_use_fintrack_scorer(fake, tmp_path):
    out, _info = _build(fake, tmp_path)
    folder = _replay_index(out)["folder"].iloc[0]
    labels = pd.read_hdf(_replay_dir(out) / "labeled-data" / folder / "CollectedData_fintrack.h5")
    assert set(labels.columns.get_level_values("scorer")) == {"fintrack"}


def test_replay_copies_the_frame_images(fake, tmp_path):
    out, _info = _build(fake, tmp_path)
    row = _replay_index(out).iloc[0]
    assert (_replay_dir(out) / "labeled-data" / row["folder"] / row["image"]).is_file()


def test_manifest_is_base_model(fake, tmp_path):
    _out, info = _build(fake, tmp_path)
    assert (info.name, info.is_base) == (BASE_MODEL_NAME, True)


def test_manifest_has_no_parent(fake, tmp_path):
    _out, info = _build(fake, tmp_path)
    assert info.parent is None


def test_manifest_training_data_counts_are_computed(fake, tmp_path):
    _out, info = _build(fake, tmp_path)
    assert info.training_data == "zf_foundation shuffle 4 (trainset97): 60 train frames, 3 setups"


def test_project_folder_not_modified(fake, tmp_path):
    def snapshot():
        return sorted(
            (str(p.relative_to(fake.root)), p.stat().st_size, p.stat().st_mtime_ns)
            for p in fake.root.rglob("*")
            if p.is_file()
        )

    before = snapshot()
    _build(fake, tmp_path)
    assert snapshot() == before


def test_existing_out_folder_refused(fake, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises((ModelError, FileExistsError)):
        build_base_package.build(fake.root, out)
