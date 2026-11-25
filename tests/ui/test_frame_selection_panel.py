"""Acceptance tests for the frame-selection panel on the Fine-tune tab (ticket #9; #1 user stories 40-43).

The catalogue fixes no widget names for the panel, so the tests find controls by what the user sees: a button whose
text contains "Add frame", "Auto-select" or "Remove", the frames-per-video spin box (the one showing 20 by default),
and the frame list (a list, table or tree outside the video list and recipe panel) whose rows mention the frame
number and "manual" or "auto". The video is 240 frames so that the default 20 frames per video fit 10 frames apart.
"""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtWidgets import QAbstractButton, QListWidget, QSpinBox, QTableWidget, QTreeWidget
from synthetic import write_avi_frames

from fintrack.core import Project
from fintrack.ui import MainWindow


def _video(path, n=240):
    return write_avi_frames(path, [np.full((48, 64), (f * 7) % 256 if f % 40 < 20 else 30, np.uint8) for f in range(n)])


def _setup(qtbot, tmp_path):
    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([_video(tmp_path / "a.avi")])
    return project, vid, _open(qtbot, project, vid)


def _open(qtbot, project, vid):
    window = MainWindow(project)
    qtbot.addWidget(window)
    workspace = window.finetune_workspace
    workspace.videos.set_current(vid)
    return workspace


def _outside_known_panels(workspace, widget):
    return not any(parent in (workspace.videos, workspace.recipe_panel) for parent in _ancestors(widget))


def _ancestors(widget):
    while widget is not None:
        yield widget
        widget = widget.parent()


def _button(workspace, text):
    found = [
        b
        for b in workspace.findChildren(QAbstractButton)
        if text.lower() in b.text().lower() and _outside_known_panels(workspace, b)
    ]
    assert len(found) == 1, f"expected one '{text}' button on the Fine-tune tab, found {len(found)}"
    return found[0]


def _frames_spin(workspace):
    found = [s for s in workspace.findChildren(QSpinBox) if s.value() == 20 and _outside_known_panels(workspace, s)]
    assert len(found) == 1, f"expected one frames-per-video spin box showing 20, found {len(found)}"
    return found[0]


def _frame_list(workspace):
    found = [
        w
        for kind in (QListWidget, QTableWidget, QTreeWidget)
        for w in workspace.findChildren(kind)
        if _outside_known_panels(workspace, w)
    ]
    assert len(found) == 1, f"expected one frame list on the Fine-tune tab, found {len(found)}"
    return found[0]


def _rows(workspace):
    """Lower-case text of each row of the frame list."""
    widget = _frame_list(workspace)
    if isinstance(widget, QListWidget):
        return [widget.item(i).text().lower() for i in range(widget.count())]
    if isinstance(widget, QTableWidget):
        return [
            " ".join((widget.item(r, c).text() if widget.item(r, c) else "") for c in range(widget.columnCount())).lower()
            for r in range(widget.rowCount())
        ]
    root = widget.invisibleRootItem()
    return [
        " ".join(root.child(r).text(c) for c in range(widget.columnCount())).lower() for r in range(root.childCount())
    ]


def _select_row(workspace, row):
    widget = _frame_list(workspace)
    if isinstance(widget, QListWidget):
        widget.setCurrentRow(row)
    elif isinstance(widget, QTableWidget):
        widget.selectRow(row)
    else:
        widget.setCurrentItem(widget.invisibleRootItem().child(row))


def _row_for(workspace, frame):
    (row,) = [r for r in _rows(workspace) if f" {frame} " in f" {r.replace(',', ' ')} "]
    return row


def _add(workspace, frame):
    workspace.player.seek(frame)
    _button(workspace, "Add frame").click()


def test_add_frame_adds_the_current_frame_of_the_current_video(qtbot, tmp_path):
    project, vid, workspace = _setup(qtbot, tmp_path)
    _add(workspace, 7)
    assert project.frame_selection(vid) == [7]


def test_add_frame_keeps_earlier_frames_and_sorts(qtbot, tmp_path):
    project, vid, workspace = _setup(qtbot, tmp_path)
    _add(workspace, 30)
    _add(workspace, 7)
    assert project.frame_selection(vid) == [7, 30]


def test_adding_the_same_frame_twice_selects_it_once(qtbot, tmp_path):
    project, vid, workspace = _setup(qtbot, tmp_path)
    _add(workspace, 7)
    _add(workspace, 7)
    assert project.frame_selection(vid) == [7]


def test_frame_list_shows_each_chosen_frame_marked_manual(qtbot, tmp_path):
    _, _, workspace = _setup(qtbot, tmp_path)
    _add(workspace, 7)
    assert "manual" in _row_for(workspace, 7)


def test_frames_per_video_defaults_to_20(qtbot, tmp_path):
    _, _, workspace = _setup(qtbot, tmp_path)
    assert _frames_spin(workspace).value() == 20


def test_auto_select_adds_the_default_20_frames(qtbot, tmp_path):
    project, vid, workspace = _setup(qtbot, tmp_path)
    _button(workspace, "Auto-select").click()
    assert len(project.frame_selection(vid)) == 20


def test_auto_select_honours_the_frames_per_video_setting(qtbot, tmp_path):
    project, vid, workspace = _setup(qtbot, tmp_path)
    _frames_spin(workspace).setValue(6)
    _button(workspace, "Auto-select").click()
    assert len(project.frame_selection(vid)) == 6


def test_auto_selected_frames_are_at_least_10_frames_apart(qtbot, tmp_path):
    project, vid, workspace = _setup(qtbot, tmp_path)
    _button(workspace, "Auto-select").click()
    frames = project.frame_selection(vid)
    assert all(b - a >= 10 for a, b in zip(frames, frames[1:]))


def test_auto_selected_frames_are_marked_auto_in_the_list(qtbot, tmp_path):
    project, vid, workspace = _setup(qtbot, tmp_path)
    _button(workspace, "Auto-select").click()
    assert all("auto" in _row_for(workspace, f) for f in project.frame_selection(vid))


def test_auto_select_keeps_manual_frames_marked_manual(qtbot, tmp_path):
    _, _, workspace = _setup(qtbot, tmp_path)
    _add(workspace, 7)
    _frames_spin(workspace).setValue(4)
    _button(workspace, "Auto-select").click()
    assert "manual" in _row_for(workspace, 7)


def test_auto_select_excludes_frames_already_selected(qtbot, tmp_path):
    project, vid, workspace = _setup(qtbot, tmp_path)
    _frames_spin(workspace).setValue(5)
    _button(workspace, "Auto-select").click()
    first = project.frame_selection(vid)
    _button(workspace, "Auto-select").click()
    assert len(project.frame_selection(vid)) == 2 * len(first)


def test_selection_is_kept_when_auto_select_runs_again(qtbot, tmp_path):
    project, vid, workspace = _setup(qtbot, tmp_path)
    _frames_spin(workspace).setValue(5)
    _button(workspace, "Auto-select").click()
    first = project.frame_selection(vid)
    _button(workspace, "Auto-select").click()
    assert set(first) <= set(project.frame_selection(vid))


def test_remove_drops_the_selected_frame(qtbot, tmp_path):
    project, vid, workspace = _setup(qtbot, tmp_path)
    _add(workspace, 7)
    _add(workspace, 30)
    _select_row(workspace, 0)
    _button(workspace, "Remove").click()
    assert project.frame_selection(vid) == [30]


def test_removed_frame_leaves_the_list(qtbot, tmp_path):
    _, _, workspace = _setup(qtbot, tmp_path)
    _add(workspace, 7)
    _add(workspace, 30)
    _select_row(workspace, 0)
    _button(workspace, "Remove").click()
    assert len(_rows(workspace)) == 1


def test_user_can_keep_adding_after_removing(qtbot, tmp_path):
    project, vid, workspace = _setup(qtbot, tmp_path)
    _add(workspace, 7)
    _select_row(workspace, 0)
    _button(workspace, "Remove").click()
    _add(workspace, 9)
    assert project.frame_selection(vid) == [9]


def test_selection_and_marks_survive_save_and_reopen(qtbot, tmp_path):
    project, vid, workspace = _setup(qtbot, tmp_path)
    _add(workspace, 7)
    _frames_spin(workspace).setValue(3)
    _button(workspace, "Auto-select").click()
    chosen = project.frame_selection(vid)
    project.save()
    reopened = Project.open(project.folder)
    window = _open(qtbot, reopened, vid)
    assert reopened.frame_selection(vid) == chosen and "manual" in _row_for(window, 7)


def test_auto_marks_survive_save_and_reopen(qtbot, tmp_path):
    project, vid, workspace = _setup(qtbot, tmp_path)
    _frames_spin(workspace).setValue(3)
    _button(workspace, "Auto-select").click()
    chosen = project.frame_selection(vid)
    project.save()
    window = _open(qtbot, Project.open(project.folder), vid)
    assert all("auto" in _row_for(window, f) for f in chosen)


def test_frame_list_is_empty_for_a_video_without_selection(qtbot, tmp_path):
    _, _, workspace = _setup(qtbot, tmp_path)
    assert _rows(workspace) == []
