"""Acceptance tests for ticket #24 (Kinematics: export), part of #16: export_kinematics writes per-file CSV and
JSON plus a summary CSV (#16 user stories 67-72, 84)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from kinematics_eval_helpers import FAMILY, bent_fish, straight_fish, vs

import fintrack
from fintrack.core.kinematics import KinematicsError, PoseFileEntry, evaluate, export_kinematics

FPS = 800.0
M = "m = tmax(theta[6])"
SET = vs("k = 2 * 3", FAMILY, M)
DEFAULT_TEXTS = {
    "origin": "origin = p_sb",
    "v_ref": "v_ref = mid(p_eyeL, p_eyeR) - p_sb",
    "v_inv": "v_inv = -v_ref",
}
# CSV round trip: pandas writes floats with full repr, so a relative tolerance of 1e-12 only absorbs formatting.
RTOL = 1e-12


def _item(path, alpha, T=6, fps=FPS, window=None, vset=SET, video_id=None, run_date=None, cutoff=None):
    entry = PoseFileEntry(Path(path), "file", video_id=video_id, run_date=run_date, fps=fps, window=window,
                          likelihood_cutoff=cutoff)
    return entry, evaluate(vset, bent_fish(alpha, T=T), fps if fps is not None else 1.0, window)


def _two(tmp_path, **kw):
    return [_item(tmp_path / "in" / "a_fintrack.h5", 20.0, **kw), _item(tmp_path / "in" / "b_fintrack.h5", 35.0, **kw)]


def _export(tmp_path, items=None, vset=SET):
    out = tmp_path / "out"
    paths = export_kinematics(items if items is not None else _two(tmp_path), vset, out)
    return out, paths


def _json(out, stem="a"):
    return json.loads((out / f"{stem}_kinematics.json").read_text(encoding="utf-8"))


def test_csv_columns_are_frame_time_window_then_traces_in_order(tmp_path):
    # #16 user story 67
    items = _two(tmp_path)
    out, _ = _export(tmp_path, items)
    df = pd.read_csv(out / "a_kinematics.csv")
    assert list(df.columns) == ["frame", "time_ms", "in_window", *items[0][1].traces]


def test_csv_has_one_row_per_track_frame(tmp_path):
    # #16 user story 67
    out, _ = _export(tmp_path, _two(tmp_path, T=6))
    assert len(pd.read_csv(out / "a_kinematics.csv")) == 6


def test_csv_values_equal_the_evaluation_traces(tmp_path):
    # #16 user story 67
    items = _two(tmp_path)
    out, _ = _export(tmp_path, items)
    df = pd.read_csv(out / "b_kinematics.csv")
    ev = items[1][1]
    assert all(np.allclose(df[c].to_numpy(), ev.traces[c], rtol=RTOL, equal_nan=True) for c in ev.traces)


def test_csv_time_ms_is_frame_times_1000_over_fps(tmp_path):
    # #16 user story 67: at 800 fps one frame is 1.25 ms
    out, _ = _export(tmp_path)
    df = pd.read_csv(out / "a_kinematics.csv")
    assert np.allclose(df["time_ms"].to_numpy(), df["frame"].to_numpy() * 1.25, rtol=RTOL)


def test_csv_time_ms_is_empty_without_fps(tmp_path):
    # #16 user story 67: NaN is written as an empty field
    out, _ = _export(tmp_path, [_item(tmp_path / "in" / "a_fintrack.h5", 20.0, fps=None)])
    assert pd.read_csv(out / "a_kinematics.csv")["time_ms"].isna().all()


def test_csv_in_window_is_one_inside_the_window_inclusive(tmp_path):
    # #16 user story 68: window (2, 4) -> frames 2, 3, 4
    out, _ = _export(tmp_path, _two(tmp_path, window=(2, 4)))
    df = pd.read_csv(out / "a_kinematics.csv")
    assert list(df.loc[df["in_window"] == 1, "frame"]) == [2, 3, 4]


def test_csv_in_window_is_all_one_without_a_window(tmp_path):
    # #16 user story 68
    out, _ = _export(tmp_path)
    assert (pd.read_csv(out / "a_kinematics.csv")["in_window"] == 1).all()


def test_csv_writes_nan_as_an_empty_field(tmp_path):
    # #16 user story 67: a frame with no keypoints gives an empty field, not "nan"
    track = straight_fish(T=3)
    track.xy[1, :, :] = np.nan
    entry = PoseFileEntry(Path("a_fintrack.h5"), "file", fps=FPS)
    out, _ = _export(tmp_path, [(entry, evaluate(SET, track, FPS))])
    frame1_line = (out / "a_kinematics.csv").read_text(encoding="utf-8").splitlines()[2]
    assert "nan" not in frame1_line.lower() and ",," in frame1_line


def test_csv_has_no_index_column(tmp_path):
    # #16 user story 67
    out, _ = _export(tmp_path)
    assert (out / "a_kinematics.csv").read_text(encoding="utf-8").splitlines()[0].startswith("frame,")


@pytest.mark.parametrize("key", [
    "format", "schema_version", "app_version", "source_pose_file", "video_id", "run_date", "fps", "frame_window",
    "likelihood_cutoff", "formulas", "reference_frame", "units", "sign_convention",
])
def test_json_has_key(tmp_path, key):
    # #16 user story 69
    out, _ = _export(tmp_path)
    assert key in _json(out)


def test_json_format_and_schema_version(tmp_path):
    # #16 user story 69
    out, _ = _export(tmp_path)
    d = _json(out)
    assert (d["format"], d["schema_version"]) == ("fintrack-kinematics", 1)


def test_json_app_version_is_the_package_version(tmp_path):
    # #16 user story 69
    out, _ = _export(tmp_path)
    assert _json(out)["app_version"] == fintrack.__version__


def test_json_source_pose_file_is_the_entry_path(tmp_path):
    # #16 user story 69
    items = _two(tmp_path)
    out, _ = _export(tmp_path, items)
    assert _json(out)["source_pose_file"] == str(items[0][0].path)


def test_json_carries_video_id_run_date_fps_and_cutoff(tmp_path):
    # #16 user story 69
    items = [_item(tmp_path / "in" / "a_fintrack.h5", 20.0, video_id="vid1", run_date="2026-01-02T10:00:00+01:00",
                   cutoff=0.6)]
    out, _ = _export(tmp_path, items)
    d = _json(out)
    assert (d["video_id"], d["run_date"], d["fps"], d["likelihood_cutoff"]) == (
        "vid1", "2026-01-02T10:00:00+01:00", FPS, 0.6)


def test_json_frame_window_is_start_end_list(tmp_path):
    # #16 user story 69
    out, _ = _export(tmp_path, _two(tmp_path, window=(2, 4)))
    assert _json(out)["frame_window"] == [2, 4]


def test_json_frame_window_is_null_without_a_window(tmp_path):
    # #16 user story 69
    out, _ = _export(tmp_path)
    assert _json(out)["frame_window"] is None


def test_json_formulas_are_every_definition_text_in_order(tmp_path):
    # #16 user story 69
    out, _ = _export(tmp_path)
    assert _json(out)["formulas"] == [d.text for d in SET.definitions]


def test_json_reference_frame_holds_the_three_pinned_row_texts(tmp_path):
    # #16 user story 69
    out, _ = _export(tmp_path)
    assert _json(out)["reference_frame"] == DEFAULT_TEXTS


def test_json_units_name_degrees_for_an_angle_column(tmp_path):
    # #16 user story 69
    out, _ = _export(tmp_path)
    assert _json(out)["units"]["theta_6"] == "deg"


def test_json_units_cover_every_trace_and_summary_column(tmp_path):
    # #16 user story 69
    items = _two(tmp_path)
    out, _ = _export(tmp_path, items)
    ev = items[0][1]
    assert set(_json(out)["units"]) >= {*ev.traces, *ev.summaries}


@pytest.mark.parametrize("word", ["counter-clockwise", "on screen"])
def test_json_sign_convention_mentions(tmp_path, word):
    # #16 user story 84: the sign statement says counter-clockwise on screen (UX round, user decision: the thesis
    # comparison is dropped, so "opposite" and "thesis" are no longer in it)
    out, _ = _export(tmp_path)
    assert word in _json(out)["sign_convention"]


def test_summary_csv_has_one_row_per_item_named_by_stem(tmp_path):
    # #16 user story 70
    out, _ = _export(tmp_path)
    assert list(pd.read_csv(out / "kinematics_summary.csv")["file"]) == ["a", "b"]


def test_summary_csv_columns_are_file_source_then_summaries(tmp_path):
    # #16 user story 70
    items = _two(tmp_path)
    out, _ = _export(tmp_path, items)
    cols = list(pd.read_csv(out / "kinematics_summary.csv").columns)
    assert cols == ["file", "source_pose_file", *items[0][1].summaries]


def test_summary_csv_values_equal_each_evaluation_summary(tmp_path):
    # #16 user story 70
    items = _two(tmp_path)
    out, _ = _export(tmp_path, items)
    got = pd.read_csv(out / "kinematics_summary.csv")["m"].to_numpy()
    assert np.allclose(got, [ev.summaries["m"] for _, ev in items], rtol=RTOL, equal_nan=True)


def test_summary_csv_source_pose_file_is_the_entry_path(tmp_path):
    # #16 user story 70
    items = _two(tmp_path)
    out, _ = _export(tmp_path, items)
    assert list(pd.read_csv(out / "kinematics_summary.csv")["source_pose_file"]) == [str(e.path) for e, _ in items]


def test_summary_csv_leaves_a_missing_summary_empty(tmp_path):
    # #16 user story 70: union of summary columns; a file whose evaluation lacks one gets an empty field
    first = _item(tmp_path / "in" / "a_fintrack.h5", 20.0)
    second = _item(tmp_path / "in" / "b_fintrack.h5", 35.0, vset=vs("k = 2 * 3"))
    out, _ = _export(tmp_path, [first, second])
    assert list(pd.read_csv(out / "kinematics_summary.csv")["m"].isna()) == [False, True]


def test_returns_paths_in_item_order_with_summary_last(tmp_path):
    # #16 user stories 67-70
    out, paths = _export(tmp_path)
    # UX round (user decision): the variable list files come before the summary
    assert [Path(p) for p in paths] == [out / "a_kinematics.csv", out / "a_kinematics.json", out / "b_kinematics.csv",
                                        out / "b_kinematics.json", out / "kinematics_variables.csv",
                                        out / "kinematics_variables.fintrack-vars", out / "kinematics_summary.csv"]


def test_every_returned_path_exists(tmp_path):
    # #16 user stories 67-70
    _, paths = _export(tmp_path)
    assert all(Path(p).is_file() for p in paths)


def test_folder_is_created_when_missing(tmp_path):
    # #16 user story 67
    out = tmp_path / "deep" / "new"
    export_kinematics(_two(tmp_path), SET, out)
    assert (out / "kinematics_summary.csv").is_file()


def test_stem_drops_a_trailing_fintrack(tmp_path):
    # #16 user story 67: fish1_fintrack.h5 -> fish1_kinematics.csv
    out, _ = _export(tmp_path, [_item(tmp_path / "in" / "fish1_fintrack.h5", 20.0)])
    assert (out / "fish1_kinematics.csv").is_file()


def test_stem_keeps_a_dlc_scorer_suffix(tmp_path):
    # #16 user story 67
    out, _ = _export(tmp_path, [_item(tmp_path / "in" / "fish1DLC_resnet50_x.h5", 20.0)])
    assert (out / "fish1DLC_resnet50_x_kinematics.csv").is_file()


def test_repeated_stems_get_numbered_in_item_order(tmp_path):
    # #16 user story 67: same name in different folders -> a, a_2
    items = [_item(tmp_path / "d1" / "a_fintrack.h5", 20.0), _item(tmp_path / "d2" / "a_fintrack.h5", 35.0)]
    out, _ = _export(tmp_path, items)
    assert sorted(p.name for p in out.glob("*_kinematics.csv")) == ["a_2_kinematics.csv", "a_kinematics.csv"]


def test_error_row_refuses_with_row_number_and_message(tmp_path):
    # #16 user story 71: names row 4 (three pinned rows, then the bad one)
    bad = vs("bad = p_t6 + p_sb")
    items = [_item(tmp_path / "in" / "a_fintrack.h5", 20.0, vset=bad)]
    with pytest.raises(KinematicsError, match=r"^Can't export:.*row 4"):
        export_kinematics(items, bad, tmp_path / "out")


def test_refusal_writes_nothing(tmp_path):
    # #16 user story 71: the folder stays empty; the refusal must be a KinematicsError, not any other exception
    out = tmp_path / "out"
    out.mkdir()
    bad = vs("bad = p_t6 + p_sb")
    items = [_item(tmp_path / "in" / "a_fintrack.h5", 20.0, vset=bad)]
    with pytest.raises(KinematicsError):
        export_kinematics(items, bad, out)
    assert list(out.iterdir()) == []


def _failing_setup(tmp_path):
    # The summary's replace fails because kinematics_summary.csv is a directory.
    out = tmp_path / "out"
    out.mkdir()
    (out / "a_kinematics.csv").write_bytes(b"old")
    (out / "a_kinematics.json").write_bytes(b"old")
    (out / "kinematics_summary.csv").mkdir()
    return out


def _one_item(tmp_path):
    return [_item(tmp_path / "in" / "a_fintrack.h5", 20.0)]


def test_failed_write_raises_kinematics_error(tmp_path):
    # #16 user story 72
    out = _failing_setup(tmp_path)
    with pytest.raises(KinematicsError):
        export_kinematics(_one_item(tmp_path), SET, out)


def test_failed_write_leaves_old_files_unchanged(tmp_path):
    # #16 user story 72
    out = _failing_setup(tmp_path)
    with pytest.raises(KinematicsError):
        export_kinematics(_one_item(tmp_path), SET, out)
    assert (out / "a_kinematics.csv").read_bytes() == b"old" and (out / "a_kinematics.json").read_bytes() == b"old"


def test_failed_write_leaves_no_new_or_temporary_files(tmp_path):
    # #16 user story 72
    out = _failing_setup(tmp_path)
    before = sorted(p.name for p in out.iterdir())
    with pytest.raises(KinematicsError):
        export_kinematics(_one_item(tmp_path), SET, out)
    assert sorted(p.name for p in out.iterdir()) == before and (out / "kinematics_summary.csv").is_dir()


def test_failed_write_error_names_the_file(tmp_path):
    # #16 user story 72
    out = _failing_setup(tmp_path)
    with pytest.raises(KinematicsError, match="kinematics_summary.csv"):
        export_kinematics(_one_item(tmp_path), SET, out)


def test_re_export_replaces_existing_files(tmp_path):
    # #16 user story 72: a second export over the first succeeds
    out, _ = _export(tmp_path)
    (out / "a_kinematics.csv").write_bytes(b"old")
    export_kinematics(_two(tmp_path), SET, out)
    assert (out / "a_kinematics.csv").read_bytes() != b"old"
