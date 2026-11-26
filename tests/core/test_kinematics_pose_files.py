"""Acceptance tests for ticket #19 (Kinematics: pose files), part of #16: reading pose files (fintrack output and
DeepLabCut single-animal files), finding a file's fps, and discovering pose files from a project's run history
(#16 user stories 1-9, 42-45)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from kinematics_pose_helpers import (
    NEW,
    NEWEST_FAILED,
    OLD,
    add_run,
    add_video,
    project_with_history,
    track,
    write_dlc,
    write_fintrack_output,
)

from fintrack.core import Project
from fintrack.core.annotate_outputs import pose_table
from fintrack.core.kinematics import (
    PoseFileEntry,
    PoseFileError,
    discover_pose_files,
    pose_file_fps,
    read_pose_file,
)

# --- read_pose_file: fintrack's own output ---------------------------------------------------------------------


def test_reads_fintrack_h5_xy_back_exactly(tmp_path):
    path = write_fintrack_output(tmp_path, "fishA.avi")
    np.testing.assert_array_equal(read_pose_file(path).xy, track().xy)


def test_reads_fintrack_h5_likelihood_back_exactly(tmp_path):
    path = write_fintrack_output(tmp_path, "fishA.avi")
    np.testing.assert_array_equal(read_pose_file(path).likelihood, track().likelihood)


def test_reads_fintrack_h5_frames_back_exactly(tmp_path):
    path = write_fintrack_output(tmp_path, "fishA.avi")
    np.testing.assert_array_equal(read_pose_file(path).frames, track().frames)


def test_reads_fintrack_csv_xy_back_within_1e9(tmp_path):
    path = write_fintrack_output(tmp_path, "fishA.avi", h5=False, csv=True).with_suffix(".csv")
    np.testing.assert_allclose(read_pose_file(path).xy, track().xy, rtol=0, atol=1e-9, equal_nan=True)


def test_reads_fintrack_csv_likelihood_back_within_1e9(tmp_path):
    path = write_fintrack_output(tmp_path, "fishA.avi", h5=False, csv=True).with_suffix(".csv")
    np.testing.assert_allclose(read_pose_file(path).likelihood, track().likelihood, rtol=0, atol=1e-9, equal_nan=True)


def test_gap_filled_point_with_zero_likelihood_is_kept_when_no_cutoff(tmp_path):
    path = write_fintrack_output(tmp_path, "fishA.avi")
    assert read_pose_file(path).xy[2, 3].tolist() == track().xy[2, 3].tolist()


def test_nan_point_stays_nan_xy(tmp_path):
    path = write_fintrack_output(tmp_path, "fishA.avi")
    assert np.isnan(read_pose_file(path).xy[1, 2]).all()


# --- read_pose_file: DeepLabCut single-animal files made elsewhere ---------------------------------------------


@pytest.mark.parametrize("suffix", [".h5", ".csv"])
def test_dlc_file_with_other_scorer_and_reversed_columns_gives_keypoints_in_fintrack_order_xy(tmp_path, suffix):
    path = write_dlc(tmp_path / f"dlc{suffix}")
    np.testing.assert_allclose(read_pose_file(path).xy, track().xy, rtol=0, atol=1e-9, equal_nan=True)


@pytest.mark.parametrize("suffix", [".h5", ".csv"])
def test_dlc_file_likelihood_in_fintrack_order(tmp_path, suffix):
    path = write_dlc(tmp_path / f"dlc{suffix}")
    np.testing.assert_allclose(read_pose_file(path).likelihood, track().likelihood, rtol=0, atol=1e-9, equal_nan=True)


def test_dlc_file_frames(tmp_path):
    path = write_dlc(tmp_path / "dlc.h5")
    np.testing.assert_array_equal(read_pose_file(path).frames, track().frames)


# --- read_pose_file: rejected files ----------------------------------------------------------------------------


def test_file_missing_one_keypoint_names_it_in_the_error(tmp_path):
    path = write_dlc(tmp_path / "dlc.h5", drop=("tail9",))
    with pytest.raises(PoseFileError, match="tail9"):
        read_pose_file(path)


def test_file_missing_two_keypoints_names_both(tmp_path):
    path = write_dlc(tmp_path / "dlc.csv", drop=("tail8", "tail9"))
    with pytest.raises(PoseFileError) as exc:
        read_pose_file(path)
    assert ("tail8" in str(exc.value), "tail9" in str(exc.value)) == (True, True)


def _multi_animal_table() -> pd.DataFrame:
    base = pose_table(track(), "DLC_multi")
    cols = pd.MultiIndex.from_tuples(
        [(s, "fish1", bp, c) for (s, bp, c) in base.columns], names=["scorer", "individuals", "bodyparts", "coords"]
    )
    return pd.DataFrame(base.to_numpy(), index=base.index, columns=cols)


def test_multi_animal_h5_is_rejected(tmp_path):
    path = tmp_path / "multi.h5"
    _multi_animal_table().to_hdf(path, key="df_with_missing", format="table", mode="w")
    with pytest.raises(PoseFileError):
        read_pose_file(path)


def test_multi_animal_csv_is_rejected(tmp_path):
    path = tmp_path / "multi.csv"
    _multi_animal_table().to_csv(path)
    with pytest.raises(PoseFileError):
        read_pose_file(path)


def test_non_pose_csv_is_rejected(tmp_path):
    path = tmp_path / "notes.csv"
    pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_csv(path)
    with pytest.raises(PoseFileError):
        read_pose_file(path)


def test_non_pose_h5_is_rejected(tmp_path):
    path = tmp_path / "notes.h5"
    pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}).to_hdf(path, key="df_with_missing", format="table", mode="w")
    with pytest.raises(PoseFileError):
        read_pose_file(path)


# --- read_pose_file: likelihood cut-off ------------------------------------------------------------------------


def test_cutoff_turns_low_likelihood_points_to_nan_xy(tmp_path):
    path = write_fintrack_output(tmp_path, "fishA.avi")
    xy = read_pose_file(path, likelihood_cutoff=0.5).xy
    expected = track().xy.copy()
    expected[2, 3] = np.nan  # likelihood 0.0
    expected[3, 4] = np.nan  # likelihood 0.4
    np.testing.assert_array_equal(xy, expected)


def test_cutoff_keeps_a_point_whose_likelihood_equals_it(tmp_path):
    path = write_fintrack_output(tmp_path, "fishA.avi")
    assert not np.isnan(read_pose_file(path, likelihood_cutoff=0.9).xy[0, 0]).any()


def test_cutoff_none_keeps_the_low_likelihood_point(tmp_path):
    path = write_fintrack_output(tmp_path, "fishA.avi")
    assert read_pose_file(path, likelihood_cutoff=None).xy[3, 4].tolist() == track().xy[3, 4].tolist()


def test_cutoff_applies_to_dlc_files_too(tmp_path):
    path = write_dlc(tmp_path / "dlc.h5")
    assert np.isnan(read_pose_file(path, likelihood_cutoff=0.5).xy[3, 4]).all()


# --- pose_file_fps ---------------------------------------------------------------------------------------------


def test_fps_comes_from_the_json_beside_a_fintrack_output(tmp_path):
    path = write_fintrack_output(tmp_path, "fishA.avi", fps=25.0)
    assert pose_file_fps(path) == 25.0


def test_fps_json_wins_over_a_matching_project_video(tmp_path):
    project = Project.create(tmp_path / "p")
    add_video(project, tmp_path / "v", "fishA.avi", fps=40.0)
    path = write_fintrack_output(tmp_path / "out", "fishA.avi", fps=25.0)
    assert pose_file_fps(path, project) == 25.0


def test_fps_from_project_video_whose_stem_prefixes_the_file_name(tmp_path):
    project = Project.create(tmp_path / "p")
    add_video(project, tmp_path / "v", "fishA.avi", fps=40.0)
    path = write_dlc(tmp_path / "fishADLC_resnet50_x.h5")
    assert pose_file_fps(path, project) == 40.0


def test_fps_is_none_when_no_json_and_no_matching_video(tmp_path):
    project = Project.create(tmp_path / "p")
    add_video(project, tmp_path / "v", "fishA.avi", fps=40.0)
    path = write_dlc(tmp_path / "other_resnet50_x.h5")
    assert pose_file_fps(path, project) is None


def test_fps_is_none_without_json_and_without_a_project(tmp_path):
    path = write_dlc(tmp_path / "fishADLC_resnet50_x.h5")
    assert pose_file_fps(path) is None


# --- discover_pose_files ---------------------------------------------------------------------------------------


def test_discovery_lists_each_successful_run_of_a_video_newest_first(tmp_path):
    project, ids, _ = project_with_history(tmp_path)
    found = [(e.video_id, e.run_date) for e in discover_pose_files(project) if e.video_id == ids["A"]]
    assert found == [(ids["A"], NEW), (ids["A"], OLD)]


def test_discovery_has_no_entry_for_a_failed_result(tmp_path):
    project, ids, _ = project_with_history(tmp_path)
    assert [e for e in discover_pose_files(project) if e.video_id == ids["B"]] == []


def test_discovery_has_no_entry_for_a_video_never_run(tmp_path):
    project, ids, _ = project_with_history(tmp_path)
    assert [e for e in discover_pose_files(project) if e.video_id == ids["C"]] == []


def test_discovery_does_not_offer_the_newest_run_when_its_result_failed(tmp_path):
    project, _, _ = project_with_history(tmp_path)
    assert NEWEST_FAILED not in [e.run_date for e in discover_pose_files(project)]


def test_discovery_entries_have_source_run(tmp_path):
    project, _, _ = project_with_history(tmp_path)
    assert {e.source for e in discover_pose_files(project)} == {"run"}


def test_discovery_entry_paths_are_the_run_output_h5(tmp_path):
    project, ids, dirs = project_with_history(tmp_path)
    found = {e.run_date: e.path for e in discover_pose_files(project)}
    assert found == {NEW: dirs[NEW] / "fishA_fintrack.h5", OLD: dirs[OLD] / "fishA_fintrack.h5"}


def test_discovery_entry_fps_comes_from_the_runs_json(tmp_path):
    project, _, _ = project_with_history(tmp_path)
    assert {e.run_date: e.fps for e in discover_pose_files(project)} == {NEW: 30.0, OLD: 20.0}


def test_discovery_entry_with_unreadable_json_has_no_fps_but_is_listed(tmp_path):
    project, _, dirs = project_with_history(tmp_path)
    (dirs[NEW] / "fishA_fintrack.json").write_text("not json", encoding="utf-8")
    assert {e.run_date: e.fps for e in discover_pose_files(project)}[NEW] is None


def test_discovery_entries_start_unticked_without_window_or_cutoff(tmp_path):
    project, _, _ = project_with_history(tmp_path)
    assert {(e.ticked, e.window, e.likelihood_cutoff) for e in discover_pose_files(project)} == {(False, None, None)}


def test_discovery_returns_an_entry_whose_output_file_is_gone(tmp_path):
    project, _, dirs = project_with_history(tmp_path)
    (dirs[NEW] / "fishA_fintrack.h5").unlink()
    assert NEW in [e.run_date for e in discover_pose_files(project)]


def test_discovery_gives_the_second_video_of_a_repeated_stem_the_suffixed_name(tmp_path):
    project = Project.create(tmp_path / "p")
    first = add_video(project, tmp_path / "v1", "fish.avi")
    second = add_video(project, tmp_path / "v2", "fish.avi")
    out = tmp_path / "out"
    add_run(project, OLD, out, {first: True, second: True})
    found = {e.video_id: e.path for e in discover_pose_files(project)}
    assert found == {first: out / "fish_fintrack.h5", second: out / "fish_2_fintrack.h5"}


def test_discovery_entries_are_pose_file_entries(tmp_path):
    project, _, _ = project_with_history(tmp_path)
    assert all(isinstance(e, PoseFileEntry) for e in discover_pose_files(project))


def test_discovery_on_a_project_without_runs_is_empty(tmp_path):
    project = Project.create(tmp_path / "p")
    add_video(project, tmp_path / "v", "fishA.avi")
    assert discover_pose_files(project) == []
