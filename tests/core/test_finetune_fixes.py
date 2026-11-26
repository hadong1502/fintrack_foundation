"""Fix-round tests for ticket #13 task 1: live temp roots, stale full-set check, cheaper plan, minors."""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest
from finetune_fakes import SHUFFLE, fake_dlc_project, labeled_project, make_library

from fintrack.core import (
    KEYPOINTS,
    FineTuneSettings,
    ModelError,
    Pose,
    heldout_split,
    mean_pixel_error,
    plan_fine_tune,
)
from fintrack.core.finetune_data import (
    full_set_frames,
    full_set_status,
    make_temp_root,
    sweep_temp_roots,
)


def _root(library_root, name):
    folder = library_root / name
    (folder / "proj").mkdir(parents=True)
    return folder


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


# -- I1: live temp roots ----------------------------------------------------------------------------------------
def test_sweep_keeps_the_callers_own_root(tmp_path):
    library = make_library(tmp_path)
    own = _root(library.root, f".finetune-20260101-000000-{os.getpid()}")
    sweep_temp_roots(library.root)
    assert own.exists()


def test_sweep_keeps_a_root_of_a_live_process(tmp_path):
    library = make_library(tmp_path)
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        live = _root(library.root, f".finetune-20260101-000000-{proc.pid}")
        sweep_temp_roots(library.root)
        assert live.exists()
    finally:
        proc.kill()
        proc.wait()


def test_sweep_removes_a_root_of_a_dead_process(tmp_path):
    library = make_library(tmp_path)
    dead = _root(library.root, f".finetune-20260101-000000-{_dead_pid()}")
    sweep_temp_roots(library.root)
    assert not dead.exists()


def test_sweep_removes_a_root_without_a_pid(tmp_path):
    library = make_library(tmp_path)
    odd = _root(library.root, ".finetune-nopid")
    sweep_temp_roots(library.root)
    assert not odd.exists()


def test_sweep_removes_an_old_root_even_if_its_process_lives(tmp_path):
    library = make_library(tmp_path)
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        old = _root(library.root, f".finetune-20260101-000000-{proc.pid}")
        long_ago = time.time() - 49 * 3600
        os.utime(old, (long_ago, long_ago))
        sweep_temp_roots(library.root)
        assert not old.exists()
    finally:
        proc.kill()
        proc.wait()


# -- minors: temp root creation -----------------------------------------------------------------------------------
def test_make_temp_root_creates_distinct_folders(tmp_path):
    first, second = make_temp_root(tmp_path), make_temp_root(tmp_path)
    assert (first != second, first.is_dir(), second.is_dir()) == (True, True, True)


def test_make_temp_root_name_ends_with_the_pid_even_after_a_collision(tmp_path):
    names = [make_temp_root(tmp_path).name for _ in range(3)]
    assert all(n.endswith(f"-{os.getpid()}") for n in names)


# -- I2: stale full set -----------------------------------------------------------------------------------------
def _corrupt_pickle(dlc):
    path = next(dlc.rglob("*.pickle"))
    with open(path, "rb") as fh:
        data, train, test, frac = pickle.load(fh)
    data[1] = {**data[1], "image": ("labeled-data", "f9", "img999.png")}
    with open(path, "wb") as fh:
        pickle.dump((data, train, test, frac), fh)


def test_full_set_frames_rejects_documentation_that_does_not_match_the_labels(tmp_path):
    dlc = fake_dlc_project(tmp_path / "dlc")
    _corrupt_pickle(dlc)
    with pytest.raises(ModelError) as exc:
        full_set_frames(dlc, SHUFFLE)
    assert str(exc.value) == "Full base training set is out of date: rebuild its training dataset."


def test_full_set_status_surfaces_the_stale_reason(tmp_path):
    dlc = fake_dlc_project(tmp_path / "dlc")
    _corrupt_pickle(dlc)
    path, reason = full_set_status(dlc, SHUFFLE)
    assert (path, "out of date" in reason) == (None, True)


def test_full_set_status_with_shuffle_accepts_a_fresh_project(tmp_path):
    dlc = fake_dlc_project(tmp_path / "dlc")
    assert full_set_status(dlc, SHUFFLE) == (dlc, "")


def test_plan_refuses_a_stale_full_set(tmp_path):
    project, _ = labeled_project(tmp_path, counts=(12,))
    dlc = fake_dlc_project(tmp_path / "dlc")
    _corrupt_pickle(dlc)
    library = make_library(tmp_path, source_project=dlc)
    with pytest.raises(ModelError, match="out of date"):
        plan_fine_tune(project, library.get("base"), library, FineTuneSettings(name="c", training_data="full"))


def test_full_set_frames_index_is_absolute_for_a_relative_folder(tmp_path, monkeypatch):
    dlc = fake_dlc_project(tmp_path / "dlc")
    monkeypatch.chdir(tmp_path)
    df = full_set_frames(os.path.relpath(dlc), SHUFFLE)
    assert os.path.isabs(df.index[0][0])


# -- cost: counts are cached --------------------------------------------------------------------------------------
@pytest.mark.parametrize("training_data", ["replay", "full"])
def test_second_plan_does_not_reread_the_extra_data(tmp_path, monkeypatch, training_data):
    project, _ = labeled_project(tmp_path, counts=(12,))
    library = make_library(tmp_path, source_project=fake_dlc_project(tmp_path / "dlc"))
    settings = FineTuneSettings(name="c", training_data=training_data)
    first = plan_fine_tune(project, library.get("base"), library, settings)
    calls = []
    real = pd.read_hdf
    monkeypatch.setattr(pd, "read_hdf", lambda *a, **k: calls.append(a) or real(*a, **k))
    second = plan_fine_tune(project, library.get("base"), library, FineTuneSettings(name="d", training_data=training_data))
    assert (calls, second.n_extra) == ([], first.n_extra)


def test_invalid_input_fails_before_reading_the_extra_data(tmp_path, monkeypatch):
    project, _ = labeled_project(tmp_path, counts=(3,))
    library = make_library(tmp_path)
    monkeypatch.setattr(pd, "read_hdf", lambda *a, **k: pytest.fail("read the extra data"))
    with pytest.raises(ModelError):
        plan_fine_tune(project, library.get("base"), library, FineTuneSettings(name="c"))


# -- minors: split and error measure ----------------------------------------------------------------------------
def test_heldout_split_ignores_duplicate_keys():
    keys = [("a", i) for i in range(20)]
    train, test = heldout_split(keys + keys, 0.10, 5)
    assert (len(test), len(train)) == (5, 15)


def test_mean_pixel_error_rejects_different_keypoint_counts():
    full = Pose(xy=np.zeros((len(KEYPOINTS), 2)))
    short = Pose(xy=np.zeros((len(KEYPOINTS) - 1, 2)))
    with pytest.raises(ValueError, match="keypoint"):
        mean_pixel_error({("a", 1): full}, {("a", 1): short})
