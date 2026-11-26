"""Acceptance tests for the fine-tune training-data writers (ticket #13 task 1; #1 fine-tuning).

DeepLabCut reads images with cv2.imread, which fails on non-ASCII paths, so everything it reads sits under an ASCII
temp root with ASCII folder names. New labels become folders new000, new001, ... (project video order); the replay set
is copied as-is (layout of the base package: <replay>/labeled-data/<folder>/); the full base set is referenced in
place through absolute index paths and never written to. Fake DeepLabCut project: tests/finetune_fakes.py.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from finetune_fakes import (
    SHUFFLE,
    expected_xy,
    fake_dlc_project,
    fake_replay,
    labeled_pose,
    labeled_project,
    make_library,
    snapshot,
)

from fintrack.core import KEYPOINTS, ModelError, image_name, read_collected_data
from fintrack.core.finetune_data import (
    TEMP_PREFIX,
    default_full_set_dir,
    full_set_frames,
    full_set_status,
    make_temp_root,
    sweep_temp_roots,
    write_full_set,
    write_new_labels,
    write_replay,
)


@pytest.fixture()
def ascii_tmp(tmp_path, monkeypatch):
    """tempfile.gettempdir() -> an ASCII folder under tmp_path."""
    folder = tmp_path / "sys_tmp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(folder))
    return folder


def _dest(tmp_path) -> Path:
    dest = tmp_path / "t" / "labeled-data"
    dest.mkdir(parents=True)
    return dest


# -- temp roots -------------------------------------------------------------------------------------------------
def test_temp_prefix_constant():
    assert TEMP_PREFIX == ".finetune-"


def test_temp_root_name_and_ascii(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    temp = make_temp_root(root)
    assert (temp.parent, temp.name.startswith(".finetune-"), str(temp).isascii()) == (root, True, True)


def test_temp_root_falls_back_to_system_temp_for_non_ascii_library(tmp_path, ascii_tmp):
    root = tmp_path / "bibliothèque"
    root.mkdir()
    temp = make_temp_root(root)
    assert (temp.parent, temp.name.startswith("fintrack-finetune-")) == (ascii_tmp, True)


def test_temp_root_needs_an_ascii_folder_when_both_are_non_ascii(tmp_path, monkeypatch):
    root = tmp_path / "bibliothèque"
    root.mkdir()
    odd_tmp = tmp_path / "tmpé"
    odd_tmp.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(odd_tmp))
    with pytest.raises(ModelError, match="ASCII"):
        make_temp_root(root)


def test_sweep_removes_stale_temp_roots(tmp_path):
    library = make_library(tmp_path)
    stale = [library.root / ".finetune-20260101-000000-1", library.root / ".finetune-20260102-000000-2"]
    for folder in stale:
        (folder / "proj" / "labeled-data").mkdir(parents=True)
        (folder / "proj" / "labeled-data" / "x.txt").write_text("x")
    sweep_temp_roots(library.root)
    assert ([f.exists() for f in stale], [m.name for m in library.list()]) == ([False, False], ["base"])


def test_sweep_returns_the_removed_paths(tmp_path):
    library = make_library(tmp_path)
    stale = [library.root / ".finetune-a", library.root / ".finetune-b"]
    for folder in stale:
        folder.mkdir()
    assert sorted(sweep_temp_roots(library.root)) == sorted(stale)


def test_sweep_keeps_model_package_files(tmp_path):
    library = make_library(tmp_path)
    (library.root / ".finetune-a").mkdir()
    sweep_temp_roots(library.root)
    assert (library.root / "base" / "fintrack_model.json").is_file()


def test_sweep_removes_system_temp_fallback_folders(tmp_path, ascii_tmp):
    library = make_library(tmp_path)
    stale, other = ascii_tmp / "fintrack-finetune-x", ascii_tmp / "something-else"
    for folder in (stale, other):
        folder.mkdir()
        (folder / "f.txt").write_text("x")
    sweep_temp_roots(library.root)
    assert (stale.exists(), other.exists()) == (False, True)


def test_library_ignores_temp_roots(tmp_path):
    library = make_library(tmp_path)
    before = [m.name for m in library.list()]
    temp = make_temp_root(library.root)
    shutil.copytree(library.root / "base", temp / "base")  # even a complete package inside a temp root
    assert [m.name for m in library.list()] == before


# -- full base training set -------------------------------------------------------------------------------------
def test_default_full_set_dir_is_the_base_models_source_project(tmp_path):
    dlc = fake_dlc_project(tmp_path / "dlc")
    assert default_full_set_dir(make_library(tmp_path, source_project=dlc)) == dlc


def test_default_full_set_dir_none_without_source_project(tmp_path):
    assert default_full_set_dir(make_library(tmp_path)) is None


def _broken(tmp_path, remove):
    folder = fake_dlc_project(tmp_path / "dlc")
    if remove == "pickle":
        for p in folder.rglob("*.pickle"):
            p.unlink()
    elif remove == "config.yaml":
        (folder / "config.yaml").unlink()
    else:
        shutil.rmtree(folder / "labeled-data")
    return folder


def _non_ascii_folder(tmp_path):
    folder = tmp_path / "projét"
    folder.mkdir()
    return folder


@pytest.mark.parametrize(
    "case, expected",
    [("none", "no folder"), ("missing", "not found"), ("non_ascii", "ASCII"), ("no_pickle", "missing"),
     ("no_config", "config.yaml"), ("no_labeled_data", "labeled-data")],
)
def test_full_set_status_reasons(tmp_path, case, expected):
    folder = {
        "none": lambda: None,
        "missing": lambda: tmp_path / "nope",
        "non_ascii": lambda: _non_ascii_folder(tmp_path),
        "no_pickle": lambda: _broken(tmp_path, "pickle"),
        "no_config": lambda: _broken(tmp_path, "config.yaml"),
        "no_labeled_data": lambda: _broken(tmp_path, "labeled-data"),
    }[case]()
    path, reason = full_set_status(folder)
    assert (path, expected in reason) == (None, True)


@pytest.mark.parametrize("remove", ["pickle", "config.yaml", "labeled-data"])
def test_full_set_status_missing_reasons_start_with_missing(tmp_path, remove):
    assert full_set_status(_broken(tmp_path, remove))[1].startswith("missing ")


def test_full_set_status_of_valid_project(tmp_path):
    dlc = fake_dlc_project(tmp_path / "dlc")
    assert full_set_status(dlc) == (dlc, "")


def test_full_set_frames_from_fake_project(tmp_path):
    dlc = fake_dlc_project(tmp_path / "dlc")  # 6 frames in f0 (0-2) and f1 (3-5); train indices 0, 2, 3, 5
    df = full_set_frames(dlc, SHUFFLE)
    assert [(i[1], i[2]) for i in df.index] == [
        ("f0", "img000.png"), ("f0", "img002.png"), ("f1", "img003.png"), ("f1", "img005.png"),
    ]


def test_full_set_frames_columns(tmp_path):
    df = full_set_frames(fake_dlc_project(tmp_path / "dlc"), SHUFFLE)
    levels = [list(df.columns.get_level_values(n).unique()) for n in range(3)]
    assert levels == [["fintrack"], list(KEYPOINTS), ["x", "y"]]


def test_full_set_frames_index_starts_with_the_absolute_labeled_data_path(tmp_path):
    dlc = fake_dlc_project(tmp_path / "dlc")
    df = full_set_frames(dlc, SHUFFLE)
    assert {Path(i[0]) for i in df.index} == {dlc / "labeled-data"} and Path(df.index[0][0]).is_absolute()


def test_full_set_frames_take_coordinates_from_the_merged_labels(tmp_path):
    df = full_set_frames(fake_dlc_project(tmp_path / "dlc"), SHUFFLE)
    expected = np.stack([expected_xy(i).reshape(-1) for i in (0, 2, 3, 5)])
    np.testing.assert_allclose(df.to_numpy(float), expected, atol=1e-9)  # float64 through h5 is exact


def test_full_set_frames_leave_the_source_untouched(tmp_path):
    dlc = fake_dlc_project(tmp_path / "dlc")
    before = snapshot(dlc)
    full_set_frames(dlc, SHUFFLE)
    assert snapshot(dlc) == before


# -- new labels -------------------------------------------------------------------------------------------------
def test_write_new_labels(tmp_path):
    project, _ids = labeled_project(tmp_path, counts=(3, 2))
    labels = project.approved_labels()
    mapping = write_new_labels(project, labels, _dest(tmp_path))
    assert sorted(mapping) == sorted((v, f) for v, fr in labels.items() for f in fr)


def test_write_new_labels_folders_follow_video_order(tmp_path):
    project, (a, b) = labeled_project(tmp_path, counts=(3, 2))
    mapping = write_new_labels(project, project.approved_labels(), _dest(tmp_path))
    assert ({mapping[(a, f)][0] for f in range(3)}, {mapping[(b, f)][0] for f in range(2)}) == ({"new000"}, {"new001"})


def test_write_new_labels_pngs(tmp_path):
    project, _ids = labeled_project(tmp_path, counts=(3, 2))
    dest = _dest(tmp_path)
    write_new_labels(project, project.approved_labels(), dest)
    assert {f.name for f in (dest / "new000").glob("*.png")} == {image_name(f) for f in range(3)}


def test_write_new_labels_collected_data_per_folder(tmp_path):
    project, _ids = labeled_project(tmp_path, counts=(3, 2))
    dest = _dest(tmp_path)
    write_new_labels(project, project.approved_labels(), dest)
    assert [(dest / f / "CollectedData_fintrack.h5").is_file() for f in ("new000", "new001")] == [True, True]


def test_write_new_labels_mapping_names_the_written_image(tmp_path):
    project, (a, _b) = labeled_project(tmp_path, counts=(3, 2))
    dest = _dest(tmp_path)
    mapping = write_new_labels(project, project.approved_labels(), dest)
    folder, image = mapping[(a, 2)]
    assert (image, (dest / folder / image).is_file()) == (image_name(2), True)


def test_write_new_labels_round_trips_the_coordinates(tmp_path):
    project, (_a, b) = labeled_project(tmp_path, counts=(3, 2))
    dest = _dest(tmp_path)
    mapping = write_new_labels(project, project.approved_labels(), dest)
    folder, image = mapping[(b, 1)]
    got = read_collected_data(dest / folder / "CollectedData_fintrack.h5")[image]
    np.testing.assert_allclose(got.xy, labeled_pose(1, 1).xy, atol=1e-9)


def test_write_new_labels_copies_the_png_bytes(tmp_path):
    project, (a, _b) = labeled_project(tmp_path, counts=(3, 2))
    dest = _dest(tmp_path)
    mapping = write_new_labels(project, project.approved_labels(), dest)
    folder, image = mapping[(a, 1)]
    assert (dest / folder / image).read_bytes() == project.label_image_path(a, 1).read_bytes()


def test_new_labels_from_non_ascii_project(tmp_path):
    project, (a, _b) = labeled_project(tmp_path, counts=(3, 2), folder="projét")
    temp = make_temp_root(make_library(tmp_path).root)
    dest = temp / "proj" / "labeled-data"
    dest.mkdir(parents=True)
    mapping = write_new_labels(project, project.approved_labels(), dest)
    folder, image = mapping[(a, 0)]
    assert (all(str(p).isascii() for p in temp.rglob("*")), (dest / folder / image).read_bytes()) == (
        True, project.label_image_path(a, 0).read_bytes(),
    )


# -- replay and full set ----------------------------------------------------------------------------------------
def test_write_replay_copies_frames(tmp_path):
    replay = fake_replay(tmp_path / "replay")  # 2 folders x 3 frames
    assert write_replay(replay, _dest(tmp_path)) == 6


def test_write_replay_files_present_and_identical(tmp_path):
    replay = fake_replay(tmp_path / "replay")
    dest = _dest(tmp_path)
    write_replay(replay, dest)
    src = replay / "labeled-data"
    names = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*.png"))
    assert (names, (dest / "r1" / "img002.png").read_bytes()) == (
        sorted(p.relative_to(src).as_posix() for p in src.rglob("*.png")), (src / "r1" / "img002.png").read_bytes(),
    )


def test_write_replay_keeps_each_folders_labels(tmp_path):
    replay = fake_replay(tmp_path / "replay")
    dest = _dest(tmp_path)
    write_replay(replay, dest)
    assert sorted(read_collected_data(dest / "r0" / "CollectedData_fintrack.h5")) == [
        "img000.png", "img001.png", "img002.png",
    ]


def test_write_full_set_returns_frame_count(tmp_path):
    dlc = fake_dlc_project(tmp_path / "dlc")
    assert write_full_set(full_set_frames(dlc, SHUFFLE), _dest(tmp_path)) == 4


def test_write_full_set_one_labels_file_per_source_folder_with_absolute_index(tmp_path):
    dlc = fake_dlc_project(tmp_path / "dlc")
    dest = _dest(tmp_path)
    write_full_set(full_set_frames(dlc, SHUFFLE), dest)
    df = pd.read_hdf(dest / "f1" / "CollectedData_fintrack.h5")
    assert ([(i[1], i[2]) for i in df.index], {Path(i[0]) for i in df.index}) == (
        [("f1", "img003.png"), ("f1", "img005.png")], {dlc / "labeled-data"},
    )


def test_write_full_set_copies_no_images(tmp_path):
    dlc = fake_dlc_project(tmp_path / "dlc")
    dest = _dest(tmp_path)
    write_full_set(full_set_frames(dlc, SHUFFLE), dest)
    assert list(dest.rglob("*.png")) == []


def test_write_full_set_writes_nothing_to_the_source(tmp_path):
    dlc = fake_dlc_project(tmp_path / "dlc")
    before = snapshot(dlc)
    write_full_set(full_set_frames(dlc, SHUFFLE), _dest(tmp_path))
    assert snapshot(dlc) == before
