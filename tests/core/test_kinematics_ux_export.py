"""UX round after PR #26 (#16), package P3, core side: Definition gains a free-text Name (label) and Note, the library
speaks plain language (no thesis, no sign talk), and Export also writes the variable list (CSV and .fintrack-vars).

Expected names and the seven fixed notes are the literal tables of the UX-round brief
(.devflow/runs/iss-16-ux-round.md, package P3)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest
from kinematics_eval_helpers import FAMILY, bent_fish

from fintrack.core import Project
from fintrack.core.kinematics import (
    Definition,
    KinematicsError,
    KinematicsState,
    LibraryEntry,
    PoseFileEntry,
    VariableSet,
    evaluate,
    export_kinematics,
    library,
    load_variable_set,
    save_variable_set,
)

FPS = 800.0

# --- Definition: label and note ----------------------------------------------------------------------------------


def test_definition_label_and_note_default_to_empty():
    d = Definition("a = p_sb")
    assert (d.label, d.note) == ("", "")


def test_definition_round_trips_label_and_note():
    d = Definition("a = p_sb", label="Swim bladder", note="Where the swim bladder is.")
    assert Definition.from_dict(d.to_dict()) == d


def test_old_definition_dict_loads_with_empty_label_and_note():
    d = Definition.from_dict({"text": "a = p_sb", "pinned": False})
    assert (d.label, d.note) == ("", "")


def test_non_text_label_or_note_loads_as_empty():
    d = Definition.from_dict({"text": "a = p_sb", "label": 3, "note": None})
    assert (d.label, d.note) == ("", "")


def _labelled_set() -> VariableSet:
    return VariableSet(VariableSet.default().definitions + (
        Definition("theta6 = angle(v_inv, p_t6 - p_sb)", label="Tail angle 6", note="Swing of tail point 6."),
        Definition("x = 1"),
    ))


def test_fintrack_vars_file_keeps_label_and_note(tmp_path):
    path = tmp_path / "set.fintrack-vars"
    save_variable_set(_labelled_set(), path)
    assert load_variable_set(path) == _labelled_set()


def test_old_fintrack_vars_file_loads_with_empty_label_and_note(tmp_path):
    path = tmp_path / "old.fintrack-vars"
    path.write_text(json.dumps({"format": "fintrack-vars", "schema_version": 1,
                                "definitions": [{"text": "x = 1", "pinned": False}]}), encoding="utf-8")
    last = load_variable_set(path).definitions[-1]
    assert (last.text, last.label, last.note) == ("x = 1", "", "")


def test_project_section_keeps_label_and_note(tmp_path):
    project = Project.create(tmp_path / "p")
    project.set_kinematics_state(KinematicsState(_labelled_set()))
    project.close()
    reopened = Project.open(tmp_path / "p")
    try:
        assert reopened.kinematics_state().variable_set == _labelled_set()
    finally:
        reopened.close()


# --- library: plain names and notes ------------------------------------------------------------------------------

NAMES = (
    "Segmented tail angle",
    "Local segment angle",
    "Inter-segment angle",
    "Cumulative tail angle",
    "Total cumulative tail angle",
    "Tail length",
    "Lateral tail position",
    "Mid-tail segmented tail angle",
    "Distal-tail segmented tail angle",
    "Mid-tail local segment angle",
    "Distal-tail local segment angle",
    "Mid-tail inter-segment angle",
    "Distal-tail inter-segment angle",
    "Angular velocity of segmented tail angle",
    "Angular velocity of local segment angle",
    "Angular velocity of inter-segment angle",
    "Angular velocity of cumulative tail angle",
    "Angular velocity of total cumulative tail angle",
    "Angular velocity of mid-tail segmented tail angle",
    "Angular velocity of distal-tail segmented tail angle",
    "Angular velocity of mid-tail local segment angle",
    "Angular velocity of distal-tail local segment angle",
    "Angular velocity of mid-tail inter-segment angle",
    "Angular velocity of distal-tail inter-segment angle",
)

FIXED_NOTES = {
    "Segmented tail angle":
        "How far each tail point has swung away from the body's midline, seen from the swim bladder.",
    "Local segment angle": "Which way each small piece of the tail points, compared with the body's midline.",
    "Inter-segment angle":
        "How sharply the tail bends at each segment compared with the segment before it (the first segment is "
        "compared with the body's midline).",
    "Cumulative tail angle": "All the bends from the first segment up to this one, added together.",
    "Total cumulative tail angle":
        "How curled the whole tail is: every bend between neighbouring segments added together.",
    "Tail length": "Length of the tail from the swim bladder to the tail tip, in pixels.",
    "Lateral tail position":
        "How far each tail point sits to the left or right of the body's midline, as a fraction of the tail length.",
}


def test_library_entry_has_no_thesis_note():
    assert "thesis_note" not in [f.name for f in dataclasses.fields(LibraryEntry)]


def test_library_names_are_the_brief_table():
    assert tuple(e.title for e in library()) == NAMES


def test_fixed_notes_are_the_brief_examples():
    by_name = {e.title: e.description for e in library()}
    assert {n: by_name[n] for n in FIXED_NOTES} == FIXED_NOTES


@pytest.mark.parametrize("index", range(7, 13))
def test_group_notes_name_the_tail_points(index):
    entry = library()[index]
    where = "tail points 4–6 (middle of the tail)" if "Mid-tail" in entry.title else "tail points 7–9 (end of the tail)"
    assert entry.description.startswith("Average of ") and where in entry.description


@pytest.mark.parametrize("index", range(13, 24))
def test_velocity_notes_say_how_fast_in_degrees_per_second(index):
    note = library()[index].description
    assert note.startswith("How fast ") and "in degrees per second (smoothed over 5 frames first)" in note


@pytest.mark.parametrize("word", ["thesis", "sign", "opposite", "θ", "φ", "Φ", "γ"])
def test_library_text_never_uses(word):
    texts = [t for e in library() for t in (e.title, e.description, *(d.label for d in e.definitions),
                                             *(d.note for d in e.definitions))]
    assert [t for t in texts if word in t.lower() or word in t] == []


def test_each_entry_row_carries_its_name_and_note():
    assert [(e.definitions[-1].label, e.definitions[-1].note) for e in library()] == [
        (e.title, e.description) for e in library()]


def test_dependency_rows_carry_their_own_names():
    by_name = {e.title: e for e in library()}
    rows = by_name["Lateral tail position"].definitions
    assert [d.label for d in rows] == ["Tail length", "Lateral tail position"]


def test_same_row_text_always_has_the_same_name():
    seen: dict[str, tuple[str, str]] = {}
    clashes = []
    for e in library():
        for d in e.definitions:
            if seen.setdefault(d.text, (d.label, d.note)) != (d.label, d.note):
                clashes.append(d.text)
    assert clashes == []


# --- export: the variable list -----------------------------------------------------------------------------------

def _set() -> VariableSet:
    return VariableSet(VariableSet.default().definitions + (
        Definition(FAMILY, label="Segmented tail angle", note="Swing of each tail point."),
        Definition("m = tmax(theta[6])", note="Largest swing of tail point 6."),
    ))


def _items(tmp_path):
    entry = PoseFileEntry(Path(tmp_path / "in" / "a_fintrack.h5"), "file", fps=FPS)
    return [(entry, evaluate(_set(), bent_fish(20.0, T=6), FPS))]


def test_export_returns_variable_files_before_the_summary(tmp_path):
    out = tmp_path / "out"
    paths = export_kinematics(_items(tmp_path), _set(), out)
    assert [Path(p) for p in paths] == [out / "a_kinematics.csv", out / "a_kinematics.json",
                                        out / "kinematics_variables.csv", out / "kinematics_variables.fintrack-vars",
                                        out / "kinematics_summary.csv"]


def test_variables_csv_has_one_row_per_definition(tmp_path):
    out = tmp_path / "out"
    export_kinematics(_items(tmp_path), _set(), out)
    df = pd.read_csv(out / "kinematics_variables.csv", keep_default_na=False, dtype=str)
    assert list(df.columns) == ["name", "variable", "formula", "type", "unit", "note"]
    assert df.values.tolist() == [
        ["Origin", "origin", "origin = p_sb", "point", "px", ""],
        ["Reference vector", "v_ref", "v_ref = mid(p_eyeL, p_eyeR) - p_sb", "vector", "px", ""],
        ["Inverse reference vector", "v_inv", "v_inv = -v_ref", "vector", "px", ""],
        ["Segmented tail angle", "theta", FAMILY, "angle", "deg", "Swing of each tail point."],
        ["", "m", "m = tmax(theta[6])", "summary", "deg", "Largest swing of tail point 6."],
    ]


def test_variables_fintrack_vars_reloads_as_the_set(tmp_path):
    out = tmp_path / "out"
    export_kinematics(_items(tmp_path), _set(), out)
    assert load_variable_set(out / "kinematics_variables.fintrack-vars") == _set()


def test_variable_files_are_rolled_back_when_the_summary_fails(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "kinematics_summary.csv").mkdir()  # the summary cannot be written
    with pytest.raises(KinematicsError):
        export_kinematics(_items(tmp_path), _set(), out)
    assert sorted(p.name for p in out.iterdir()) == ["kinematics_summary.csv"]


def test_existing_variable_files_survive_a_failed_export(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "kinematics_variables.csv").write_bytes(b"old")
    (out / "kinematics_summary.csv").mkdir()
    with pytest.raises(KinematicsError):
        export_kinematics(_items(tmp_path), _set(), out)
    assert (out / "kinematics_variables.csv").read_bytes() == b"old"


def test_sign_convention_is_plain_and_has_no_thesis(tmp_path):
    out = tmp_path / "out"
    export_kinematics(_items(tmp_path), _set(), out)
    text = json.loads((out / "a_kinematics.json").read_text(encoding="utf-8"))["sign_convention"]
    assert text == "Angles are counter-clockwise on screen positive (image y pointing down is accounted for)"
