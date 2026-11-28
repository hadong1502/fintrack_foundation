"""Regression tests for the #16 final-review fix pass (UI): the missing-keypoint note under the plot, evaluation
errors worded apart from read errors, Export never raising into Qt, relocating a run output through a real
MainWindow, the error span not selected while typing, the frame window default and clamping, any read error when
adding a file, and a corrupt Kinematics section in the project file."""

from __future__ import annotations

import json
import shutil

import numpy as np
from kinematics_pose_helpers import add_run, add_video, write_dlc, write_fintrack_output
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QCheckBox, QSpinBox

from fintrack.core import KEYPOINTS, Project

WAIT = 5000
A = "a = angle(v_inv, p_t6 - p_sb)"
RUN = "2026-01-02T10:00:00+01:00"


def _window(qtbot, project):
    from fintrack.ui import MainWindow

    window = MainWindow(project)
    qtbot.addWidget(window)
    return window


def _tab(qtbot, tmp_path, names=("fishA.h5",), gaps=()):
    tab = _window(qtbot, Project.create(tmp_path / "p")).kinematics_tab
    tab.files_panel.ask_fps = lambda p: 100.0
    paths = [write_dlc(tmp_path / n) for n in names]
    if gaps:
        _with_gaps(paths[0], gaps)
    tab.files_panel.add_files(paths)
    for p in paths:
        tab.files_panel.set_ticked(p, True)
    row = tab.table.add_row(A)
    tab.table.check_now()
    tab.table.select_row(row)
    return tab, paths


def _with_gaps(path, frames):
    """Rewrite a DLC h5 so the given frames have a missing tail9 (NaN x and y)."""
    import pandas as pd

    table = pd.read_hdf(path)
    for col in table.columns:
        if col[1] == KEYPOINTS[-1] and col[2] in ("x", "y"):
            table.loc[list(frames), col] = np.nan
    table.to_hdf(path, key="df_with_missing", format="table", mode="w")


# --- item 2: missing-keypoint note -----------------------------------------------------------------------------------


def test_missing_keypoint_frames_are_reported_under_the_plot(qtbot, tmp_path):
    tab, _ = _tab(qtbot, tmp_path, gaps=[0, 2])  # track() already lacks a keypoint at frame 1
    expected = "fishA: 3 frames have missing keypoints; values that use them are empty there (not interpolated)."
    qtbot.waitUntil(lambda: expected in tab.preview_message.text(), timeout=WAIT)
    assert "Couldn't" not in tab.preview_message.text()


def test_unticked_file_gets_no_missing_keypoint_note(qtbot, tmp_path):
    tab, paths = _tab(qtbot, tmp_path, names=("fishA.h5", "fishB.h5"))
    qtbot.waitUntil(lambda: "fishB: 1 frames" in tab.preview_message.text(), timeout=WAIT)
    tab.files_panel.set_ticked(paths[1], False)
    qtbot.waitUntil(lambda: "fishB" not in tab.preview_message.text(), timeout=WAIT)


# --- item 5: evaluation errors and Export never escape ------------------------------------------------------------


def test_preview_evaluation_failure_is_worded_couldnt_evaluate(qtbot, tmp_path, monkeypatch):
    import fintrack.ui.kinematics.preview as pv

    def broken(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(pv, "evaluate", broken)
    tab, _ = _tab(qtbot, tmp_path)
    qtbot.waitUntil(lambda: "Couldn't evaluate fishA: boom" in tab.preview_message.text(), timeout=WAIT)
    assert "Couldn't read" not in tab.preview_message.text()


def test_export_shows_any_exception_in_the_message(qtbot, tmp_path, monkeypatch):
    import fintrack.ui.kinematics.tab as tab_module

    def broken(*a, **k):
        raise ValueError("unexpected")

    monkeypatch.setattr(tab_module, "export_kinematics", broken)
    tab, _ = _tab(qtbot, tmp_path)
    tab.choose_export_folder = lambda suggested: str(tmp_path / "out")
    qtbot.mouseClick(tab.export_button, Qt.LeftButton)
    assert tab.export() == [] and "unexpected" in tab.export_message.text()


def test_export_of_a_set_using_a_reserved_name_row_is_refused_not_raised(qtbot, tmp_path):
    tab, _ = _tab(qtbot, tmp_path)
    tab.table.add_row("angle = 5")
    tab.table.add_row("x = angle * 2")
    tab.table.check_now()
    tab.choose_export_folder = lambda suggested: str(tmp_path / "out")
    assert tab.export() == [] and tab.export_message.text().startswith("Can't export:")


# --- item 4: relocating a run output through a real MainWindow ----------------------------------------------------


def test_relocated_run_output_gets_its_fps_previews_and_survives_reopen(qtbot, tmp_path):
    project = Project.create(tmp_path / "proj")
    vid = add_video(project, tmp_path / "vids", "fish.avi", fps=25.0)
    old_dir, new_dir = tmp_path / "run_out", tmp_path / "moved"
    pose = write_fintrack_output(old_dir, "fish.avi", fps=50.0)
    add_run(project, RUN, old_dir, {vid: True})
    shutil.move(str(old_dir), str(new_dir))
    moved = new_dir / pose.name

    window = _window(qtbot, project)
    panel = window.kinematics_tab.files_panel
    assert panel.is_missing(pose)
    panel.relocate(pose, moved)
    entry = panel.entries()[0]
    assert (entry.path, entry.fps) == (moved, 50.0)  # fps from the json beside the new place

    tab = window.kinematics_tab
    panel.set_ticked(moved, True)
    row = tab.table.add_row(A)
    tab.table.check_now()
    tab.table.select_row(row)
    qtbot.waitUntil(lambda: tab.plot.curve_labels() == [f"{vid}: a"], timeout=WAIT)

    folder = project.folder
    window.close()
    project.close()
    reopened = _window(qtbot, Project.open(folder)).kinematics_tab.files_panel
    entry = reopened.entries()[0]
    assert (entry.path, entry.fps, entry.ticked, reopened.is_missing(moved)) == (moved, 50.0, True, False)


def test_relocated_external_file_keeps_its_fps_when_nothing_better_is_known(qtbot, tmp_path):
    tab, paths = _tab(qtbot, tmp_path)
    copy = tmp_path / "copy.h5"
    shutil.copy(paths[0], copy)
    tab.files_panel.relocate(paths[0], copy)
    assert tab.files_panel.entries()[0].fps == 100.0


# --- item 11: the error span is shown, not selected ---------------------------------------------------------------


def test_error_span_is_not_selected_in_the_field_being_edited(qtbot, tmp_path):
    window = _window(qtbot, Project.create(tmp_path / "p"))
    window.show()
    window.activateWindow()
    qtbot.waitUntil(lambda: QApplication.activeWindow() is window, timeout=WAIT)
    table = window.kinematics_tab.table
    row = table.add_row("")
    edit = table.table.cellWidget(row, 1)  # UX round (user decision): Formula is the second column
    edit.setFocus()
    qtbot.waitUntil(edit.hasFocus, timeout=WAIT)
    qtbot.keyClicks(edit, "x = p_t6 + p_sb")
    table.check_now()
    assert not table.status_text(row).startswith("✓")
    assert not edit.hasSelectedText()
    assert table.highlighted_span(row) is not None
    qtbot.keyClicks(edit, "1")
    assert edit.text() == "x = p_t6 + p_sb1"


def test_highlight_is_cleared_once_the_row_checks_clean(qtbot, tmp_path):
    window = _window(qtbot, Project.create(tmp_path / "p"))
    table = window.kinematics_tab.table
    row = table.add_row("x = p_t6 + p_sb")
    table.check_now()
    assert table.highlighted_span(row) is not None
    table.set_row_text(row, "x = p_t6 - p_sb")
    table.check_now()
    assert table.highlighted_span(row) is None


# --- item 12: frame window ---------------------------------------------------------------------------------------


def test_ticking_window_defaults_to_the_whole_recording(qtbot, tmp_path):
    tab, paths = _tab(qtbot, tmp_path)
    panel = tab.files_panel
    box = next(w for w in panel.findChildren(QCheckBox) if w.text() == "Window")
    box.setChecked(True)
    assert panel.entries()[0].window == (0, 4)  # the DLC file holds frames 0..4


def test_window_spin_boxes_are_clamped_to_the_recording(qtbot, tmp_path):
    tab, paths = _tab(qtbot, tmp_path)
    panel = tab.files_panel
    panel.set_window(paths[0], (1, 3))
    start, end = [w for w in panel.findChildren(QSpinBox) if w.isEnabled()][:2]
    assert (start.minimum(), end.maximum()) == (0, 4)
    assert start.maximum() <= end.value() and end.minimum() >= start.value()


def test_set_window_keeps_start_before_end_and_inside_the_recording(qtbot, tmp_path):
    tab, paths = _tab(qtbot, tmp_path)
    panel = tab.files_panel
    panel.set_window(paths[0], (3, 1))
    assert panel.entries()[0].window == (1, 3)
    panel.set_window(paths[0], (-5, 100))
    assert panel.entries()[0].window == (0, 4)


def test_reversed_window_saved_in_the_project_never_reaches_evaluation(qtbot, tmp_path):
    from dataclasses import replace

    project = Project.create(tmp_path / "p")
    path = write_dlc(tmp_path / "fishA.h5")
    from fintrack.core.kinematics import PoseFileEntry

    entry = PoseFileEntry(path=path, source="external", fps=100.0, ticked=True, window=(4, 1))
    project.set_kinematics_state(replace(project.kinematics_state(), pose_files=(entry,)))
    tab = _window(qtbot, project).kinematics_tab
    assert tab.files_panel.entries()[0].window == (1, 4)
    row = tab.table.add_row(A)
    tab.table.check_now()
    tab.table.select_row(row)
    qtbot.waitUntil(lambda: tab.plot.curve_labels() == ["fishA: a"], timeout=WAIT)
    assert "Couldn't" not in tab.preview_message.text()


# --- item 14: any read error when adding a file -------------------------------------------------------------------


def test_adding_a_csv_with_non_numeric_cells_shows_couldnt_read(qtbot, tmp_path):
    path = write_dlc(tmp_path / "bad.csv")
    lines = path.read_text(encoding="utf-8").splitlines()
    cells = lines[4].split(",")
    cells[1] = "abc"
    lines[4] = ",".join(cells)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    panel = _window(qtbot, Project.create(tmp_path / "p")).kinematics_tab.files_panel
    panel.ask_fps = lambda p: 100.0
    assert panel.add_files([path]) == []
    assert panel.error_label.text().startswith("Couldn't read bad.csv")


# --- item 17: a corrupt Kinematics section never stops the tab from building ---------------------------------------


def test_corrupt_kinematics_section_opens_with_defaults_and_a_message(qtbot, tmp_path):
    project = Project.create(tmp_path / "p")
    folder = project.folder
    project.close()
    pfile = folder / "fintrack_project.json"
    data = json.loads(pfile.read_text(encoding="utf-8"))
    data["kinematics"] = {"variable_set": {"definitions": "nope"}, "pose_files": [{"path": None}]}
    pfile.write_text(json.dumps(data), encoding="utf-8")
    tab = _window(qtbot, Project.open(folder)).kinematics_tab
    assert tab is not None and tab.table.row_count() == 3
    assert "Kinematics settings" in tab.state_message.text() and "\n" not in tab.state_message.text()
