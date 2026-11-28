"""Acceptance tests for ticket #18 (Kinematics: interfaces and tab shell), part of #16: public names, signatures,
shared types, serialisation, the project section and the dependency declaration."""

from __future__ import annotations

import importlib
import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from fintrack.core import PROJECT_FILE, FintrackError, Project

REPO_ROOT = Path(__file__).resolve().parents[2]
E = inspect.Parameter.empty


def _k():
    return importlib.import_module("fintrack.core.kinematics")


def _params(obj):
    return [(p.name, p.default) for p in inspect.signature(obj).parameters.values()]


def _entry(**over):
    fields = dict(
        path=Path("runs") / "fish1.h5",
        source="run",
        video_id="fish1",
        run_date="2026-11-01",
        fps=30.0,
        ticked=True,
        window=(10, 250),
        likelihood_cutoff=0.6,
    )
    fields.update(over)
    return _k().PoseFileEntry(**fields)


def _json_round_trip(d):
    return json.loads(json.dumps(d))


# --- errors


def test_kinematics_error_is_a_fintrack_error():
    assert issubclass(_k().KinematicsError, FintrackError)


def test_pose_file_error_is_a_kinematics_error():
    assert issubclass(_k().PoseFileError, _k().KinematicsError)


# --- constants


def test_value_type_members_and_values():
    assert {m.name: m.value for m in _k().ValueType} == {
        "POINT": "point",
        "VECTOR": "vector",
        "NUMBER": "number",
        "ANGLE": "angle",
        "SUMMARY": "summary",
    }


def test_reference_frame_names():
    assert _k().REFERENCE_FRAME_NAMES == ("origin", "v_ref", "v_inv")


def test_keypoint_names_follow_the_fintrack_order():
    assert _k().KEYPOINT_NAMES == ("p_eyeL", "p_eyeR", "p_sb") + tuple(f"p_t{i}" for i in range(1, 10))


# --- dataclasses and serialisation


def test_definition_pinned_defaults_to_false():
    assert _k().Definition("a = p_sb").pinned is False


def test_definition_is_frozen():
    d = _k().Definition("a = p_sb")
    with pytest.raises(Exception):
        d.text = "b = p_sb"


def test_definition_round_trips_through_dict():
    d = _k().Definition("a = p_sb", pinned=True)
    assert _k().Definition.from_dict(d.to_dict()) == d


def test_variable_set_default_texts_in_order():
    vs = _k().VariableSet.default()
    assert [d.text for d in vs.definitions] == [
        "origin = p_sb",
        "v_ref = mid(p_eyeL, p_eyeR) - p_sb",
        "v_inv = -v_ref",
    ]


def test_variable_set_default_rows_are_all_pinned():
    assert all(d.pinned for d in _k().VariableSet.default().definitions)


def test_variable_set_to_dict_carries_schema_version_1():
    assert _k().VariableSet.default().to_dict()["schema_version"] == 1


def test_variable_set_to_dict_lists_one_entry_per_definition():
    assert len(_k().VariableSet.default().to_dict()["definitions"]) == 3


def test_variable_set_round_trips_through_dict():
    k = _k()
    vs = k.VariableSet(k.VariableSet.default().definitions + (k.Definition("L = |p_t9 - p_sb|"),))
    assert k.VariableSet.from_dict(vs.to_dict()) == vs


def test_variable_set_round_trips_through_json_text():
    k = _k()
    vs = k.VariableSet.default()
    assert k.VariableSet.from_dict(_json_round_trip(vs.to_dict())) == vs


def test_pose_file_entry_optional_fields_default():
    e = _k().PoseFileEntry(path=Path("a.h5"), source="external")
    assert (e.video_id, e.run_date, e.fps, e.ticked, e.window, e.likelihood_cutoff) == (
        None,
        None,
        None,
        False,
        None,
        None,
    )


def test_pose_file_entry_round_trips_all_fields():
    e = _entry()
    assert _k().PoseFileEntry.from_dict(e.to_dict()) == e


def test_pose_file_entry_round_trips_through_json_text():
    e = _entry()
    assert _k().PoseFileEntry.from_dict(_json_round_trip(e.to_dict())) == e


def test_pose_file_entry_round_trip_keeps_window_a_tuple():
    assert _k().PoseFileEntry.from_dict(_json_round_trip(_entry().to_dict())).window == (10, 250)


def test_pose_file_entry_round_trip_keeps_path_a_path():
    assert isinstance(_k().PoseFileEntry.from_dict(_json_round_trip(_entry().to_dict())).path, Path)


def test_pose_file_entry_round_trips_with_only_required_fields():
    e = _k().PoseFileEntry(path=Path("a.csv"), source="external")
    assert _k().PoseFileEntry.from_dict(e.to_dict()) == e


def test_kinematics_state_pose_files_default_to_empty():
    k = _k()
    assert k.KinematicsState(k.VariableSet.default()).pose_files == ()


def test_kinematics_state_round_trips_through_dict():
    k = _k()
    s = k.KinematicsState(k.VariableSet.default(), (_entry(), _entry(path=Path("b.csv"), source="external")))
    assert k.KinematicsState.from_dict(s.to_dict()) == s


def test_kinematics_state_round_trips_through_json_text():
    k = _k()
    s = k.KinematicsState(k.VariableSet.default(), (_entry(),))
    assert k.KinematicsState.from_dict(_json_round_trip(s.to_dict())) == s


def test_row_check_constructs_with_catalogue_fields():
    k = _k()
    r = k.RowCheck(
        name="theta", ok=True, message="", span=None, value_type=k.ValueType.ANGLE, unit="deg", members=(1, 2)
    )
    assert (r.name, r.ok, r.members) == ("theta", True, (1, 2))


def test_geometry_item_label_defaults_to_empty():
    assert _k().GeometryItem(kind="point", xy=np.zeros((2, 1, 2))).label == ""


def test_evaluation_constructs_with_catalogue_fields():
    ev = _k().Evaluation(
        checks=[], traces={}, summaries={}, value_types={}, units={}, geometry={}, frames=np.arange(3)
    )
    assert list(ev.frames) == [0, 1, 2]


def test_library_entry_constructs_with_catalogue_fields():
    k = _k()
    # UX round (user decision): LibraryEntry.thesis_note is removed
    le = k.LibraryEntry(title="t", definitions=(k.Definition("a = p_sb"),), description="d")
    assert le.title == "t"


# --- signatures


@pytest.mark.parametrize(
    "name, expected",
    [
        ("check_variable_set", [("variable_set", E)]),
        ("save_variable_set", [("variable_set", E), ("path", E)]),
        ("load_variable_set", [("path", E)]),
        ("read_pose_file", [("path", E), ("likelihood_cutoff", None)]),
        ("discover_pose_files", [("project", E)]),
        ("pose_file_fps", [("path", E), ("project", None)]),
        ("evaluate", [("variable_set", E), ("track", E), ("fps", E), ("window", None), ("geometry_frames", None)]),
        ("example_pose", []),
        ("library", []),
        ("export_kinematics", [("items", E), ("variable_set", E), ("folder", E)]),
    ],
)
def test_public_function_has_catalogue_parameters(name, expected):
    assert _params(getattr(_k(), name)) == expected


def test_project_kinematics_state_takes_no_arguments():
    assert _params(Project.kinematics_state) == [("self", E)]


def test_project_set_kinematics_state_takes_a_state():
    assert _params(Project.set_kinematics_state) == [("self", E), ("state", E)]


# --- project section


def test_new_project_has_default_variable_set(tmp_path):
    p = Project.create(tmp_path / "p")
    assert p.kinematics_state().variable_set == _k().VariableSet.default()


def test_new_project_has_no_pose_files(tmp_path):
    p = Project.create(tmp_path / "p")
    assert p.kinematics_state().pose_files == ()


def test_kinematics_state_survives_close_and_reopen(tmp_path):
    k = _k()
    state = k.KinematicsState(
        k.VariableSet(k.VariableSet.default().definitions + (k.Definition("L = |p_t9 - p_sb|"),)),
        (_entry(), _entry(path=tmp_path / "ext.csv", source="external", video_id=None, window=None)),
    )
    p = Project.create(tmp_path / "p")
    p.set_kinematics_state(state)
    p.close()
    q = Project.open(tmp_path / "p")
    assert q.kinematics_state() == state


def test_project_file_without_kinematics_section_opens_with_default(tmp_path):
    p = Project.create(tmp_path / "p")
    p.close()
    path = tmp_path / "p" / PROJECT_FILE
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("kinematics", None)
    path.write_text(json.dumps(data), encoding="utf-8")
    q = Project.open(tmp_path / "p")
    assert q.kinematics_state().variable_set == _k().VariableSet.default()


# --- dependency


def test_pyqtgraph_is_a_pyproject_dependency():
    deps = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    assert any(str(d).lower().startswith("pyqtgraph") for d in deps)


def test_pyqtgraph_is_in_environment_file():
    env = yaml.safe_load((REPO_ROOT / "environment.yml").read_text(encoding="utf-8"))
    entries = []
    for d in env["dependencies"]:
        entries += d["pip"] if isinstance(d, dict) and "pip" in d else [d]
    assert any(str(e).lower().startswith("pyqtgraph") for e in entries)
