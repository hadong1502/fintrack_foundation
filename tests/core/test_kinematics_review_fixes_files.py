"""Regression tests for the #16 final-review fix pass (pose files, project state, library wording): .h5 files holding
pickled objects are refused, fps from the project video matches whole stems, discovery falls back to the video's fps,
strict booleans when loading, a corrupt Kinematics section opens with defaults, and glossary wording."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from kinematics_pose_helpers import NEW, add_video, project_with_history, write_dlc

from fintrack.core import Project
from fintrack.core.kinematics import (
    Definition,
    KinematicsState,
    PoseFileEntry,
    PoseFileError,
    VariableSet,
    discover_pose_files,
    library,
    load_variable_set,
    pose_file_fps,
    read_pose_file,
)

# --- item 9: .h5 with pickled Python objects ------------------------------------------------------------------------

PICKLE_MESSAGE = "This .h5 file stores Python objects; fintrack won't open it for safety."


def test_h5_with_an_object_column_is_refused(tmp_path):
    path = tmp_path / "objects.h5"
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": [{"x": 1}, [1, 2]]})  # object dtype: stored pickled
    with pytest.warns(Warning):
        frame.to_hdf(path, key="df", format="fixed", mode="w")
    with pytest.raises(PoseFileError) as info:
        read_pose_file(path)
    assert PICKLE_MESSAGE in str(info.value)


def test_fixed_format_dlc_h5_still_loads(tmp_path):
    from kinematics_pose_helpers import dlc_table, track

    path = tmp_path / "fixedDLC_resnet50.h5"
    dlc_table().to_hdf(path, key="df_with_missing", format="fixed", mode="w")
    np.testing.assert_array_equal(read_pose_file(path).xy, track().xy)


def test_a_non_hdf5_file_named_h5_is_still_a_pose_file_error(tmp_path):
    path = tmp_path / "junk.h5"
    path.write_bytes(b"not an hdf5 file at all")
    with pytest.raises(PoseFileError):
        read_pose_file(path)


# --- item 15: fps from the project video matches whole stems ------------------------------------------------------


def test_fps_prefers_the_longest_matching_video_stem(tmp_path):
    project = Project.create(tmp_path / "p")
    add_video(project, tmp_path / "v", "fish1.avi", fps=40.0)
    add_video(project, tmp_path / "v", "fish10.avi", fps=50.0)
    path = write_dlc(tmp_path / "fish10_dlc.h5")
    assert pose_file_fps(path, project) == 50.0


def test_fps_does_not_take_a_shorter_stem_that_ends_mid_number(tmp_path):
    project = Project.create(tmp_path / "p")
    add_video(project, tmp_path / "v", "fish1.avi", fps=40.0)
    path = write_dlc(tmp_path / "fish10_dlc.h5")
    assert pose_file_fps(path, project) is None


def test_fps_does_not_take_a_shorter_stem_that_ends_mid_word(tmp_path):
    project = Project.create(tmp_path / "p")
    add_video(project, tmp_path / "v", "fish.avi", fps=40.0)
    path = write_dlc(tmp_path / "fishA_dlc.h5")
    assert pose_file_fps(path, project) is None


def test_fps_matches_the_exact_stem(tmp_path):
    project = Project.create(tmp_path / "p")
    add_video(project, tmp_path / "v", "fish1.avi", fps=40.0)
    path = write_dlc(tmp_path / "fish1.h5")
    assert pose_file_fps(path, project) == 40.0


# --- item 4: discovery falls back to the matching project video's fps ---------------------------------------------


def test_discovery_uses_the_video_fps_when_the_runs_json_is_gone(tmp_path):
    project, _, dirs = project_with_history(tmp_path)
    (dirs[NEW] / "fishA_fintrack.json").unlink()
    assert {e.run_date: e.fps for e in discover_pose_files(project)}[NEW] == 40.0


def test_discovery_uses_the_video_fps_when_the_runs_json_has_no_fps(tmp_path):
    project, _, dirs = project_with_history(tmp_path)
    (dirs[NEW] / "fishA_fintrack.json").write_text(json.dumps({"model": "m"}), encoding="utf-8")
    assert {e.run_date: e.fps for e in discover_pose_files(project)}[NEW] == 40.0


# --- item 16: strict booleans when loading --------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["false", "true", 1, "yes", None, [True]])
def test_definition_pinned_accepts_only_json_true(value):
    assert Definition.from_dict({"text": "x = 1", "pinned": value}).pinned is False


def test_definition_pinned_true_still_loads():
    assert Definition.from_dict({"text": "x = 1", "pinned": True}).pinned is True


@pytest.mark.parametrize("value", ["false", "true", 1, None])
def test_pose_file_entry_ticked_accepts_only_json_true(value):
    entry = PoseFileEntry.from_dict({"path": "a.h5", "source": "external", "ticked": value})
    assert entry.ticked is False


def test_shared_variable_set_cannot_pin_rows_with_a_string(tmp_path):
    path = tmp_path / "shared.fintrack-vars"
    defs = [d.to_dict() for d in VariableSet.default().definitions] + [{"text": "x = 1", "pinned": "false"}]
    path.write_text(json.dumps({"format": "fintrack-vars", "schema_version": 1, "definitions": defs}), encoding="utf-8")
    loaded = load_variable_set(path)
    assert [d.pinned for d in loaded.definitions] == [True, True, True, False]


# --- item 17: a corrupt Kinematics section opens with defaults ----------------------------------------------------


def _corrupt(tmp_path, section):
    project = Project.create(tmp_path / "p")
    folder = project.folder
    project.close()
    pfile = folder / "fintrack_project.json"
    data = json.loads(pfile.read_text(encoding="utf-8"))
    data["kinematics"] = section
    pfile.write_text(json.dumps(data), encoding="utf-8")
    return Project.open(folder)


@pytest.mark.parametrize(
    "section",
    [
        "garbage",
        {"variable_set": "x"},
        {"variable_set": {"definitions": [{"text": 5}]}},
        {"variable_set": {"definitions": "nope"}},
        {"pose_files": [{"path": None}]},
    ],
    ids=["string", "set-not-dict", "text-not-str", "defs-not-list", "bad-pose-file"],
)
def test_corrupt_kinematics_section_opens_with_defaults_and_a_message(tmp_path, section):
    project = _corrupt(tmp_path, section)
    try:
        state = project.kinematics_state()
        assert isinstance(state, KinematicsState)
        assert state.variable_set == VariableSet.default() or section != "garbage"
        assert project.kinematics_state_error()
    finally:
        project.close()


def test_one_bad_pose_file_keeps_the_good_ones(tmp_path):
    good = PoseFileEntry(path=tmp_path / "good.h5", source="external", fps=25.0)
    section = KinematicsState(VariableSet.default(), (good,)).to_dict()
    section["pose_files"].append({"path": "bad.h5", "source": "external", "fps": "fast"})
    project = _corrupt(tmp_path, section)
    try:
        assert project.kinematics_state().pose_files == (good,) and project.kinematics_state_error()
    finally:
        project.close()


def test_a_clean_kinematics_section_has_no_error(tmp_path):
    project = Project.create(tmp_path / "p")
    try:
        assert project.kinematics_state_error() is None
    finally:
        project.close()


# --- item 3: glossary wording ---------------------------------------------------------------------------------------


def test_library_descriptions_say_inter_segment_angles_not_joint_angles():
    # UX round (user decision): the Notes are the brief's plain sentences, so the glossary term lives in the Names
    descriptions = [e.description for e in library()]
    assert [d for d in descriptions if "joint angle" in d.lower()] == []
    assert sum("inter-segment angle" in e.title.lower() for e in library()) == 6


# --- item 19: the dead stubs module is gone -------------------------------------------------------------------------


def test_stubs_module_is_gone():
    import importlib.util

    assert importlib.util.find_spec("fintrack.core.kinematics.stubs") is None
