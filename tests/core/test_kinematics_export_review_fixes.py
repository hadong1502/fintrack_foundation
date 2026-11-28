"""Regression tests for the #16 final-review fix pass (export and .fintrack-vars files): the missing-keypoint count in
each export's json, rollback that never deletes an unrestored backup, unique stems, and plain file permissions."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest
from kinematics_eval_helpers import KEYPOINT_NAMES, bent_fish, vs

from fintrack.core.kinematics import KinematicsError, PoseFileEntry, evaluate, export_kinematics, save_variable_set
from fintrack.core.kinematics import export as export_module

FPS = 800.0
SET = vs("a6 = angle(v_inv, p_t6 - p_sb)")


def _item(path, track=None):
    track = track if track is not None else bent_fish(20.0, T=6)
    return PoseFileEntry(Path(path), "external", fps=FPS), evaluate(SET, track, FPS)


# --- item 2: frames with missing keypoints -------------------------------------------------------------------------


def test_evaluation_counts_frames_with_any_missing_keypoint():
    track = bent_fish(20.0, T=6)
    track.xy[1, KEYPOINT_NAMES.index("p_t9")] = float("nan")
    track.xy[4, KEYPOINT_NAMES.index("p_eyeL"), 0] = float("nan")
    track.xy[4, KEYPOINT_NAMES.index("p_t2")] = float("nan")
    assert evaluate(SET, track, FPS).frames_with_missing_keypoints == 2


def test_export_json_records_frames_with_missing_keypoints(tmp_path):
    track = bent_fish(20.0, T=6)
    track.xy[[0, 3, 5], KEYPOINT_NAMES.index("p_t9")] = float("nan")
    export_kinematics([_item(tmp_path / "in" / "a.h5", track)], SET, tmp_path / "out")
    data = json.loads((tmp_path / "out" / "a_kinematics.json").read_text(encoding="utf-8"))
    assert data["frames_with_missing_keypoints"] == 3


def test_export_json_records_zero_missing_frames_for_a_complete_track(tmp_path):
    export_kinematics([_item(tmp_path / "in" / "a.h5")], SET, tmp_path / "out")
    data = json.loads((tmp_path / "out" / "a_kinematics.json").read_text(encoding="utf-8"))
    assert data["frames_with_missing_keypoints"] == 0


# --- item 6: rollback keeps a backup it could not restore ----------------------------------------------------------


def _fail_summary_and_restore(monkeypatch, out: Path):
    """os.replace fails when moving the new summary into place, and again when moving a backup back."""
    real = os.replace

    def replace(src, dst):
        src, dst = Path(src), Path(dst)
        if dst.name == "kinematics_summary.csv" or (src.name.endswith(".old.tmp") and dst.parent == out):
            raise PermissionError(13, "The file is locked")
        return real(src, dst)

    monkeypatch.setattr(export_module.os, "replace", replace)


def test_backup_whose_restore_failed_is_kept_and_named(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    (out / "a_kinematics.csv").write_bytes(b"old csv")
    _fail_summary_and_restore(monkeypatch, out)
    with pytest.raises(KinematicsError) as info:
        export_kinematics([_item(tmp_path / "in" / "a.h5")], SET, out)
    backups = [p for p in out.iterdir() if p.name.endswith(".old.tmp")]
    assert len(backups) == 1 and backups[0].read_bytes() == b"old csv"
    assert backups[0].name in str(info.value)


def test_restored_backups_leave_no_backup_files(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    (out / "a_kinematics.csv").write_bytes(b"old csv")
    real = os.replace

    def replace(src, dst):
        if Path(dst).name == "kinematics_summary.csv":
            raise PermissionError(13, "The file is locked")
        return real(src, dst)

    monkeypatch.setattr(export_module.os, "replace", replace)
    with pytest.raises(KinematicsError):
        export_kinematics([_item(tmp_path / "in" / "a.h5")], SET, out)
    assert sorted(p.name for p in out.iterdir()) == ["a_kinematics.csv"]
    assert (out / "a_kinematics.csv").read_bytes() == b"old csv"


# --- item 7: unique, case-insensitive stems ------------------------------------------------------------------------


def _written_csvs(out: Path) -> list[str]:
    return sorted(p.name for p in out.glob("*_kinematics.csv"))


def test_stems_never_collide_with_generated_suffixes(tmp_path):
    items = [_item(tmp_path / "d1" / "a.h5"), _item(tmp_path / "d2" / "a.h5"), _item(tmp_path / "d3" / "a_2.h5")]
    paths = export_kinematics(items, SET, tmp_path / "out")
    assert _written_csvs(tmp_path / "out") == ["a_2_2_kinematics.csv", "a_2_kinematics.csv", "a_kinematics.csv"]
    assert len({p.name.lower() for p in paths}) == len(paths) == 9  # UX round: + the two variable list files


def test_stems_differing_only_in_case_do_not_collide(tmp_path):
    items = [_item(tmp_path / "d1" / "Fish.h5"), _item(tmp_path / "d2" / "fish.h5")]
    paths = export_kinematics(items, SET, tmp_path / "out")
    assert len({p.name.lower() for p in paths}) == len(paths) == 7  # UX round: + the two variable list files
    assert len(list((tmp_path / "out").glob("*_kinematics.csv"))) == 2


# --- item 18: plain file permissions -------------------------------------------------------------------------------


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def test_export_files_get_the_permissions_of_a_plainly_opened_file(tmp_path):
    out = tmp_path / "out"
    paths = export_kinematics([_item(tmp_path / "in" / "a.h5")], SET, out)
    plain = out / "plain.txt"
    with open(plain, "w", encoding="utf-8") as f:
        f.write("x")
    assert {_mode(p) for p in paths} == {_mode(plain)}


def test_variable_set_file_gets_the_permissions_of_a_plainly_opened_file(tmp_path):
    target = tmp_path / "set.fintrack-vars"
    save_variable_set(SET, target)
    plain = tmp_path / "plain.txt"
    with open(plain, "w", encoding="utf-8") as f:
        f.write("x")
    assert _mode(target) == _mode(plain)

