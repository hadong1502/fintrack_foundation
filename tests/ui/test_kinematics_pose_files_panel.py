"""Acceptance tests for ticket #19 (Kinematics: pose files), part of #16: the pose-file list of the Kinematics tab
(#16 user stories 1-9, 42-45), driven through the PoseFilesPanel public seams."""

from __future__ import annotations

import shutil

from kinematics_pose_helpers import (
    NEW,
    OLD,
    add_run,
    add_video,
    project_with_history,
    write_dlc,
    write_fintrack_output,
)

from fintrack.core import Project
from fintrack.core.kinematics import Definition, KinematicsState, VariableSet
from fintrack.ui.kinematics import KinematicsTab, PoseFilesPanel


def _panel(qtbot, project):
    panel = PoseFilesPanel(project)
    qtbot.addWidget(panel)
    panel.ask_fps = lambda path: 99.0
    return panel


def _entry(panel, path):
    return next(e for e in panel.entries() if e.path == path)


def _by_video(panel, video_id):
    return [e for e in panel.entries() if e.video_id == video_id]


def _write_ext(tmp_path, name):
    (tmp_path / "ext").mkdir(exist_ok=True)
    return write_dlc(tmp_path / "ext" / name)


def _external(panel, tmp_path, name="ext.csv", fps=25.0):
    """Add a DLC csv as an external file; returns its path."""
    path = _write_ext(tmp_path, name)
    panel.ask_fps = lambda p: fps
    panel.add_files([path])
    return path


# --- run rows --------------------------------------------------------------------------------------------------


def test_one_row_per_video_with_a_successful_run(qtbot, tmp_path):
    project, ids, _ = project_with_history(tmp_path)
    assert [e.video_id for e in _panel(qtbot, project).entries()] == [ids["A"]]


def test_newest_successful_run_is_the_default_choice(qtbot, tmp_path):
    project, ids, _ = project_with_history(tmp_path)
    assert _by_video(_panel(qtbot, project), ids["A"])[0].run_date == NEW


def test_run_rows_have_source_run(qtbot, tmp_path):
    project, _, _ = project_with_history(tmp_path)
    assert {e.source for e in _panel(qtbot, project).entries()} == {"run"}


def test_run_row_fps_comes_from_the_runs_json(qtbot, tmp_path):
    project, ids, _ = project_with_history(tmp_path)
    assert _by_video(_panel(qtbot, project), ids["A"])[0].fps == 30.0


def test_run_dates_lists_successful_runs_newest_first_without_the_failed_one(qtbot, tmp_path):
    project, ids, _ = project_with_history(tmp_path)
    assert _panel(qtbot, project).run_dates(ids["A"]) == [NEW, OLD]


def test_run_dates_of_a_video_whose_only_result_failed_is_empty(qtbot, tmp_path):
    project, ids, _ = project_with_history(tmp_path)
    assert _panel(qtbot, project).run_dates(ids["B"]) == []


def test_choosing_the_older_run_changes_the_row_run_date(qtbot, tmp_path):
    project, ids, _ = project_with_history(tmp_path)
    panel = _panel(qtbot, project)
    panel.choose_run(ids["A"], OLD)
    assert _by_video(panel, ids["A"])[0].run_date == OLD


def test_choosing_the_older_run_points_the_row_at_that_runs_file(qtbot, tmp_path):
    project, ids, dirs = project_with_history(tmp_path)
    panel = _panel(qtbot, project)
    panel.choose_run(ids["A"], OLD)
    assert _by_video(panel, ids["A"])[0].path == dirs[OLD] / "fishA_fintrack.h5"


def test_choosing_a_run_keeps_one_row_for_the_video(qtbot, tmp_path):
    project, ids, _ = project_with_history(tmp_path)
    panel = _panel(qtbot, project)
    panel.choose_run(ids["A"], OLD)
    assert len(_by_video(panel, ids["A"])) == 1


def test_row_for_a_deleted_output_file_is_still_listed(qtbot, tmp_path):
    project, ids, dirs = project_with_history(tmp_path)
    (dirs[NEW] / "fishA_fintrack.h5").unlink()
    assert [e.video_id for e in _panel(qtbot, project).entries()] == [ids["A"]]


def test_row_for_a_deleted_output_file_is_missing(qtbot, tmp_path):
    project, _, dirs = project_with_history(tmp_path)
    path = dirs[NEW] / "fishA_fintrack.h5"
    path.unlink()
    assert _panel(qtbot, project).is_missing(path) is True


def test_row_for_an_existing_output_file_is_not_missing(qtbot, tmp_path):
    project, _, dirs = project_with_history(tmp_path)
    assert _panel(qtbot, project).is_missing(dirs[NEW] / "fishA_fintrack.h5") is False


def test_second_video_of_a_repeated_stem_maps_to_the_suffixed_file(qtbot, tmp_path):
    project = Project.create(tmp_path / "p")
    first = add_video(project, tmp_path / "v1", "fish.avi")
    second = add_video(project, tmp_path / "v2", "fish.avi")
    out = tmp_path / "out"
    add_run(project, OLD, out, {first: True, second: True})
    panel = _panel(qtbot, project)
    assert _by_video(panel, second)[0].path == out / "fish_2_fintrack.h5"


# --- adding external files -------------------------------------------------------------------------------------


def test_adding_an_external_csv_lists_it_with_source_external(qtbot, tmp_path):
    panel = _panel(qtbot, Project.create(tmp_path / "p"))
    path = _write_ext(tmp_path, "ext.csv")
    panel.add_files([path])
    assert [(e.path, e.source) for e in panel.entries()] == [(path, "external")]


def test_adding_an_external_h5_lists_it(qtbot, tmp_path):
    panel = _panel(qtbot, Project.create(tmp_path / "p"))
    path = _write_ext(tmp_path, "ext.h5")
    panel.add_files([path])
    assert [e.path for e in panel.entries()] == [path]


def test_add_files_returns_the_added_entries(qtbot, tmp_path):
    panel = _panel(qtbot, Project.create(tmp_path / "p"))
    path = _write_ext(tmp_path, "ext.csv")
    assert [e.path for e in panel.add_files([path])] == [path]


def test_external_file_added_is_unticked_without_window_or_cutoff(qtbot, tmp_path):
    panel = _panel(qtbot, Project.create(tmp_path / "p"))
    path = _write_ext(tmp_path, "ext.csv")
    panel.add_files([path])
    e = _entry(panel, path)
    assert (e.ticked, e.window, e.likelihood_cutoff) == (False, None, None)


def test_file_missing_a_keypoint_is_not_added(qtbot, tmp_path):
    panel = _panel(qtbot, Project.create(tmp_path / "p"))
    (tmp_path / "ext").mkdir()
    bad = write_dlc(tmp_path / "ext" / "bad.h5", drop=("tail9",))
    panel.add_files([bad])
    assert panel.entries() == []


def test_file_missing_a_keypoint_shows_the_keypoint_in_the_error_label(qtbot, tmp_path):
    panel = _panel(qtbot, Project.create(tmp_path / "p"))
    (tmp_path / "ext").mkdir()
    bad = write_dlc(tmp_path / "ext" / "bad.h5", drop=("tail9",))
    panel.add_files([bad])
    assert "tail9" in panel.error_label.text()


def test_a_valid_file_is_added_even_when_another_in_the_same_call_is_invalid(qtbot, tmp_path):
    panel = _panel(qtbot, Project.create(tmp_path / "p"))
    good = _write_ext(tmp_path, "good.csv")
    bad = write_dlc(tmp_path / "ext" / "bad.h5", drop=("tail9",))
    panel.add_files([bad, good])
    assert [e.path for e in panel.entries()] == [good]


def test_fps_from_json_is_used_without_asking(qtbot, tmp_path):
    panel = _panel(qtbot, Project.create(tmp_path / "p"))
    asked = []
    panel.ask_fps = lambda p: asked.append(p) or 99.0
    path = write_fintrack_output(tmp_path / "ext", "fishA.avi", fps=25.0)
    panel.add_files([path])
    assert (asked, _entry(panel, path).fps) == ([], 25.0)


def test_fps_is_asked_when_unknown_and_stored(qtbot, tmp_path):
    panel = _panel(qtbot, Project.create(tmp_path / "p"))
    path = _write_ext(tmp_path, "ext.csv")
    panel.ask_fps = lambda p: 500.0
    panel.add_files([path])
    assert _entry(panel, path).fps == 500.0


def test_ask_fps_receives_the_file_path(qtbot, tmp_path):
    panel = _panel(qtbot, Project.create(tmp_path / "p"))
    path = _write_ext(tmp_path, "ext.csv")
    asked = []
    panel.ask_fps = lambda p: asked.append(p) or 500.0
    panel.add_files([path])
    assert [str(p) for p in asked] == [str(path)]


def test_cancelling_the_fps_question_does_not_add_the_file(qtbot, tmp_path):
    panel = _panel(qtbot, Project.create(tmp_path / "p"))
    panel.ask_fps = lambda p: None
    panel.add_files([_write_ext(tmp_path, "ext.csv")])
    assert panel.entries() == []


# --- ticks, windows, cut-offs, remove, relocate ----------------------------------------------------------------


def test_set_ticked_ticks_a_run_row(qtbot, tmp_path):
    project, _, dirs = project_with_history(tmp_path)
    panel = _panel(qtbot, project)
    path = dirs[NEW] / "fishA_fintrack.h5"
    panel.set_ticked(path, True)
    assert _entry(panel, path).ticked is True


def test_set_ticked_off_unticks(qtbot, tmp_path):
    project, _, dirs = project_with_history(tmp_path)
    panel = _panel(qtbot, project)
    path = dirs[NEW] / "fishA_fintrack.h5"
    panel.set_ticked(path, True)
    panel.set_ticked(path, False)
    assert _entry(panel, path).ticked is False


def test_set_window_stores_the_inclusive_frame_range(qtbot, tmp_path):
    project, _, dirs = project_with_history(tmp_path)
    panel = _panel(qtbot, project)
    path = dirs[NEW] / "fishA_fintrack.h5"
    panel.set_window(path, (1, 3))
    assert _entry(panel, path).window == (1, 3)


def test_set_window_none_clears_it(qtbot, tmp_path):
    project, _, dirs = project_with_history(tmp_path)
    panel = _panel(qtbot, project)
    path = dirs[NEW] / "fishA_fintrack.h5"
    panel.set_window(path, (1, 3))
    panel.set_window(path, None)
    assert _entry(panel, path).window is None


def test_set_likelihood_cutoff_stores_it_on_an_external_file(qtbot, tmp_path):
    panel = _panel(qtbot, Project.create(tmp_path / "p"))
    path = _external(panel, tmp_path)
    panel.set_likelihood_cutoff(path, 0.5)
    assert _entry(panel, path).likelihood_cutoff == 0.5


def test_set_likelihood_cutoff_none_turns_it_off(qtbot, tmp_path):
    panel = _panel(qtbot, Project.create(tmp_path / "p"))
    path = _external(panel, tmp_path)
    panel.set_likelihood_cutoff(path, 0.5)
    panel.set_likelihood_cutoff(path, None)
    assert _entry(panel, path).likelihood_cutoff is None


def test_remove_drops_the_external_row(qtbot, tmp_path):
    panel = _panel(qtbot, Project.create(tmp_path / "p"))
    path = _external(panel, tmp_path)
    panel.remove(path)
    assert panel.entries() == []


def test_remove_leaves_the_file_on_disk(qtbot, tmp_path):
    panel = _panel(qtbot, Project.create(tmp_path / "p"))
    path = _external(panel, tmp_path)
    panel.remove(path)
    assert path.is_file()


def test_external_file_moved_away_is_missing(qtbot, tmp_path):
    panel = _panel(qtbot, Project.create(tmp_path / "p"))
    path = _external(panel, tmp_path)
    path.unlink()
    assert panel.is_missing(path) is True


def test_relocate_to_a_copy_clears_missing(qtbot, tmp_path):
    panel = _panel(qtbot, Project.create(tmp_path / "p"))
    path = _external(panel, tmp_path)
    copy = tmp_path / "ext" / "copy.csv"
    shutil.copy(path, copy)
    path.unlink()
    panel.relocate(path, copy)
    assert panel.is_missing(copy) is False


def test_relocate_replaces_the_rows_path(qtbot, tmp_path):
    panel = _panel(qtbot, Project.create(tmp_path / "p"))
    path = _external(panel, tmp_path)
    copy = tmp_path / "ext" / "copy.csv"
    shutil.copy(path, copy)
    path.unlink()
    panel.relocate(path, copy)
    assert [e.path for e in panel.entries()] == [copy]


def test_relocate_keeps_the_rows_tick(qtbot, tmp_path):
    panel = _panel(qtbot, Project.create(tmp_path / "p"))
    path = _external(panel, tmp_path)
    panel.set_ticked(path, True)
    copy = tmp_path / "ext" / "copy.csv"
    shutil.copy(path, copy)
    panel.relocate(path, copy)
    assert _entry(panel, copy).ticked is True


# --- signal ----------------------------------------------------------------------------------------------------


def test_entries_changed_is_emitted_after_a_tick(qtbot, tmp_path):
    project, _, dirs = project_with_history(tmp_path)
    panel = _panel(qtbot, project)
    with qtbot.waitSignal(panel.entriesChanged, timeout=1000):
        panel.set_ticked(dirs[NEW] / "fishA_fintrack.h5", True)


def test_entries_changed_is_emitted_after_choosing_a_run(qtbot, tmp_path):
    project, ids, _ = project_with_history(tmp_path)
    panel = _panel(qtbot, project)
    with qtbot.waitSignal(panel.entriesChanged, timeout=1000):
        panel.choose_run(ids["A"], OLD)


def test_entries_changed_is_emitted_after_adding_a_file(qtbot, tmp_path):
    panel = _panel(qtbot, Project.create(tmp_path / "p"))
    path = _write_ext(tmp_path, "ext.csv")
    with qtbot.waitSignal(panel.entriesChanged, timeout=1000):
        panel.add_files([path])


def test_entries_changed_is_emitted_after_removing_a_file(qtbot, tmp_path):
    panel = _panel(qtbot, Project.create(tmp_path / "p"))
    path = _external(panel, tmp_path)
    with qtbot.waitSignal(panel.entriesChanged, timeout=1000):
        panel.remove(path)


# --- saved in the project --------------------------------------------------------------------------------------


def test_a_tick_is_saved_in_the_project_state(qtbot, tmp_path):
    project, _, dirs = project_with_history(tmp_path)
    path = dirs[NEW] / "fishA_fintrack.h5"
    _panel(qtbot, project).set_ticked(path, True)
    assert [(e.path, e.ticked) for e in project.kinematics_state().pose_files if e.ticked] == [(path, True)]


def test_pose_file_changes_leave_the_variable_set_untouched(qtbot, tmp_path):
    project, _, dirs = project_with_history(tmp_path)
    custom = VariableSet(definitions=(Definition("a = p_sb"),))
    project.set_kinematics_state(KinematicsState(custom))
    _panel(qtbot, project).set_ticked(dirs[NEW] / "fishA_fintrack.h5", True)
    assert project.kinematics_state().variable_set == custom


def _reopened_tab(qtbot, project):
    from fintrack.ui import MainWindow

    folder = project.folder
    project.close()
    window = MainWindow(Project.open(folder))
    qtbot.addWidget(window)
    return window.kinematics_tab


def _configured(qtbot, tmp_path):
    """A panel with: run A switched to the older run, ticked, window (1, 3); an external file ticked, cut-off 0.5,
    window (0, 2), fps 500."""
    project, ids, dirs = project_with_history(tmp_path)
    panel = _panel(qtbot, project)
    panel.choose_run(ids["A"], OLD)
    run_path = dirs[OLD] / "fishA_fintrack.h5"
    panel.set_ticked(run_path, True)
    panel.set_window(run_path, (1, 3))
    ext = _write_ext(tmp_path, "ext.csv")
    panel.ask_fps = lambda p: 500.0
    panel.add_files([ext])
    panel.set_ticked(ext, True)
    panel.set_likelihood_cutoff(ext, 0.5)
    panel.set_window(ext, (0, 2))
    return project, panel, run_path, ext


def test_reopened_project_shows_the_same_entries(qtbot, tmp_path):
    project, panel, _, _ = _configured(qtbot, tmp_path)
    expected = panel.entries()
    assert _reopened_tab(qtbot, project).files_panel.entries() == expected


def test_reopened_project_keeps_the_chosen_older_run(qtbot, tmp_path):
    project, panel, run_path, _ = _configured(qtbot, tmp_path)
    reopened = _reopened_tab(qtbot, project).files_panel
    assert _entry(reopened, run_path).run_date == OLD


def test_reopened_project_keeps_ticks_and_windows_of_the_run_row(qtbot, tmp_path):
    project, panel, run_path, _ = _configured(qtbot, tmp_path)
    e = _entry(_reopened_tab(qtbot, project).files_panel, run_path)
    assert (e.ticked, e.window) == (True, (1, 3))


def test_reopened_project_keeps_the_external_file_with_cutoff_window_and_fps(qtbot, tmp_path):
    project, panel, _, ext = _configured(qtbot, tmp_path)
    e = _entry(_reopened_tab(qtbot, project).files_panel, ext)
    assert (e.source, e.ticked, e.likelihood_cutoff, e.window, e.fps) == ("external", True, 0.5, (0, 2), 500.0)


# --- the tab ---------------------------------------------------------------------------------------------------


def test_kinematics_tab_files_panel_is_a_pose_files_panel(qtbot, tmp_path):
    tab = KinematicsTab(Project.create(tmp_path / "p"))
    qtbot.addWidget(tab)
    assert isinstance(tab.files_panel, PoseFilesPanel)
