"""Acceptance tests for the label review grid (ticket #11; #1 user stories 52-53).

Tiles are found through `grid.tiles` (each exposes video_id, frame, flags, decision). Actions are the buttons
"Approve", "Reject", "Relabel": per tile (a descendant of the tile) or one shared row; `_act` uses whichever exists.
Making a tile current is done by clicking it. Labels: video "a" frames 3, 7 (clean) and 9 (eyes swapped), video "b"
frame 5 (clean). _pose(): bladder (25,24), eyes at x=15, tail every 3 px; head 10 px, tail 27 px -> ratio 2.7, inside
the 1.8-9.0 range, even spacing, inside the 64x48 frame: no QC flag. Swapping the two eyes flips the sign test of
eye_sides_swapped, so a swapped pose raises "eyes_swapped" (#1 user story 52).
"""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractButton, QApplication, QLabel
from synthetic import write_avi

from fintrack.core import KEYPOINT_COLORS, KEYPOINTS, Pose, Project
from fintrack.ui import LabelingWindow, MainWindow, ReviewGrid


def _pose(dx=0.0, swapped=False) -> Pose:
    xy = np.full((len(KEYPOINTS), 2), np.nan)
    xy[0], xy[1], xy[2] = (15 + dx, 26), (15 + dx, 22), (25 + dx, 24)
    for k in range(1, 10):
        xy[2 + k] = (25 + dx + 3 * k, 24)
    if swapped:
        xy[[0, 1]] = xy[[1, 0]]
    return Pose(xy=xy)


def make_project(tmp_path, n_clean_extra=0):
    project = Project.create(tmp_path / "proj")
    a, b = project.add_videos([write_avi(tmp_path / "a.avi", n=20), write_avi(tmp_path / "b.avi", n=20)])
    labels = {3: _pose(), 7: _pose(1.0), 9: _pose(2.0, swapped=True)}
    for k in range(n_clean_extra):
        labels[10 + k] = _pose()
    project.save_labels(a, labels)
    project.save_labels(b, {5: _pose(3.0)})
    return project, a, b


def open_grid(qtbot, project, width=600, height=800):
    grid = ReviewGrid(project)
    qtbot.addWidget(grid)
    grid.resize(width, height)
    grid.show()
    qtbot.waitExposed(grid)
    return grid


def _find(grid, video, frame):
    (i,) = [i for i, t in enumerate(grid.tiles) if (t.video_id, t.frame) == (video, frame)]
    return i


def _click_tile(grid, i):
    tile = grid.tiles[i]
    QTest.mouseClick(tile, Qt.LeftButton, Qt.NoModifier, tile.rect().center())


def _act(grid, i, text):
    """Click the `text` action for tile i: its own button if tiles carry them, else the shared one."""
    _click_tile(grid, i)
    own = [b for b in grid.tiles[i].findChildren(QAbstractButton) if b.text().lower() == text.lower()]
    if own:
        own[0].click()
        return
    shared = [
        b
        for b in grid.findChildren(QAbstractButton)
        if b.text().lower() == text.lower() and not any(b in t.findChildren(QAbstractButton) for t in grid.tiles)
    ]
    assert len(shared) == 1, f"expected one shared '{text}' button, found {len(shared)}"
    shared[0].click()


def press(grid, key, modifier=Qt.NoModifier):
    QTest.keyClick(grid, key, modifier)


def _texts(tile):
    return " ".join(label.text() for label in tile.findChildren(QLabel)).lower()


def _decisions(grid):
    return [t.decision for t in grid.tiles]


# -- tiles, overlay, QC -----------------------------------------------------------------------------------------
def test_one_tile_per_labeled_frame_in_project_order(qtbot, tmp_path):
    project, a, b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    assert [(t.video_id, t.frame) for t in grid.tiles] == [(a, 3), (a, 7), (a, 9), (b, 5)]


def test_unlabeled_project_has_no_tiles(qtbot, tmp_path):
    project = Project.create(tmp_path / "proj")
    project.add_videos([write_avi(tmp_path / "a.avi", n=20)])
    grid = open_grid(qtbot, project)
    assert grid.tiles == []


def test_tile_caption_names_video_and_frame(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    assert f"{a} frame 7" in _texts(grid.tiles[_find(grid, a, 7)])


def test_clean_pose_has_no_flags(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    assert grid.tiles[_find(grid, a, 3)].flags == []


def test_swapped_eyes_pose_is_flagged(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    assert [f.code for f in grid.tiles[_find(grid, a, 9)].flags] == ["eyes_swapped"]


def test_flag_message_is_in_the_tooltip(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    tile = grid.tiles[_find(grid, a, 9)]
    assert tile.flags[0].message in tile.toolTip()


def test_flag_message_is_in_the_caption_line(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    tile = grid.tiles[_find(grid, a, 9)]
    assert tile.flags[0].message.lower() in _texts(tile)


def test_clean_tile_has_no_flag_message(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    flagged = grid.tiles[_find(grid, a, 9)].flags[0].message.lower()
    assert flagged not in _texts(grid.tiles[_find(grid, a, 3)])


def test_flagged_tile_has_a_coloured_border(qtbot, tmp_path):
    # Corner pixel (1, 1) lies on the border, not on the thumbnail: it differs between a flagged and a clean tile.
    project, a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    clean = grid.tiles[_find(grid, a, 3)].grab().toImage().pixelColor(1, 1)
    flagged = grid.tiles[_find(grid, a, 9)].grab().toImage().pixelColor(1, 1)
    assert clean != flagged


def test_unreviewed_tiles_say_not_reviewed(qtbot, tmp_path):
    project, _a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    assert "not reviewed" in _texts(grid.tiles[0]) and grid.tiles[0].decision is None


def test_saved_decisions_are_shown_on_tiles(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    project.set_review_decision(a, 7, "rejected")
    grid = open_grid(qtbot, project)
    tile = grid.tiles[_find(grid, a, 7)]
    assert tile.decision == "rejected" and "rejected" in _texts(tile)


def test_decision_of_unlabeled_frame_shows_no_tile(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    project.set_review_decision(a, 15, "approved")  # frame 15 has no label
    grid = open_grid(qtbot, project)
    assert len(grid.tiles) == 4


def _has_colour(tile, rgb, tol=40):
    image = tile.grab().toImage()
    for y in range(image.height()):
        for x in range(image.width()):
            c = image.pixelColor(x, y)
            if max(abs(c.red() - rgb[0]), abs(c.green() - rgb[1]), abs(c.blue() - rgb[2])) <= tol:
                return True
    return False


@pytest.mark.parametrize("name", ["eye_left", "eye_right", "swimbladder"])
def test_overlay_draws_head_points_in_their_colours(qtbot, tmp_path, name):
    # Frames are uniform grey, so a magenta/cyan/yellow pixel can only come from the overlay dots.
    project, a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    assert _has_colour(grid.tiles[_find(grid, a, 3)], KEYPOINT_COLORS[name])


# -- decisions in the grid (memory until saved) ------------------------------------------------------------------
@pytest.mark.parametrize(("button", "decision"), [("Approve", "approved"), ("Reject", "rejected")])
def test_button_sets_the_tile_decision(qtbot, tmp_path, button, decision):
    project, a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    i = _find(grid, a, 7)
    _act(grid, i, button)
    assert grid.tiles[i].decision == decision


def test_button_acts_only_on_its_tile(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    _act(grid, _find(grid, a, 7), "Approve")
    assert _decisions(grid) == [None, "approved", None, None]


def test_clicking_a_tile_makes_it_current(qtbot, tmp_path):
    project, _a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    _click_tile(grid, 2)
    assert grid.current == 2


def test_current_starts_on_the_first_tile(qtbot, tmp_path):
    project, _a, _b = make_project(tmp_path)
    assert open_grid(qtbot, project).current == 0


def test_a_key_approves_the_current_tile(qtbot, tmp_path):
    project, _a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    _click_tile(grid, 1)
    press(grid, Qt.Key_A)
    assert _decisions(grid) == [None, "approved", None, None]


def test_r_key_rejects_the_current_tile(qtbot, tmp_path):
    project, _a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    _click_tile(grid, 3)
    press(grid, Qt.Key_R)
    assert _decisions(grid) == [None, None, None, "rejected"]


def test_right_and_left_move_by_one_tile(qtbot, tmp_path):
    project, _a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    press(grid, Qt.Key_Right)
    press(grid, Qt.Key_Right)
    press(grid, Qt.Key_Left)
    assert grid.current == 1


def test_left_stops_at_the_first_tile(qtbot, tmp_path):
    project, _a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    press(grid, Qt.Key_Left)
    assert grid.current == 0


def test_right_stops_at_the_last_tile(qtbot, tmp_path):
    project, _a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    for _ in range(10):
        press(grid, Qt.Key_Right)
    assert grid.current == 3


def test_down_then_up_moves_by_a_row(qtbot, tmp_path):
    project, _a, _b = make_project(tmp_path, n_clean_extra=8)  # 12 tiles; at 600 px wide a row is well under 12
    grid = open_grid(qtbot, project)
    press(grid, Qt.Key_Down)
    moved = grid.current
    press(grid, Qt.Key_Up)
    assert moved > 0 and grid.current == 0


def test_keys_decide_tiles_after_moving(qtbot, tmp_path):
    project, _a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    press(grid, Qt.Key_Right)
    press(grid, Qt.Key_A)
    press(grid, Qt.Key_Right)
    press(grid, Qt.Key_R)
    assert _decisions(grid) == [None, "approved", "rejected", None]


def test_approve_then_reject_overrides(qtbot, tmp_path):
    project, _a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    press(grid, Qt.Key_A)
    press(grid, Qt.Key_R)
    assert grid.tiles[0].decision == "rejected"


def test_decision_text_follows_the_tile(qtbot, tmp_path):
    project, _a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    press(grid, Qt.Key_A)
    assert "approved" in _texts(grid.tiles[0]) and "not reviewed" not in _texts(grid.tiles[0])


# -- saving ------------------------------------------------------------------------------------------------------
def test_decisions_are_not_stored_before_save(qtbot, tmp_path):
    project, _a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    press(grid, Qt.Key_A)
    assert project.review_decisions() == {}


def test_save_button_stores_decisions(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    press(grid, Qt.Key_A)
    press(grid, Qt.Key_Right)
    press(grid, Qt.Key_R)
    grid.save_button.click()
    assert project.review_decisions() == {(a, 3): "approved", (a, 7): "rejected"}


def test_saved_decisions_survive_reopening(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    press(grid, Qt.Key_A)
    grid.save_button.click()
    assert Project.open(project.folder).review_decisions() == {(a, 3): "approved"}


def test_ctrl_s_saves(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    press(grid, Qt.Key_A)
    press(grid, Qt.Key_S, Qt.ControlModifier)
    assert project.review_decisions() == {(a, 3): "approved"}


def test_closing_saves_unsaved_decisions(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    press(grid, Qt.Key_A)
    grid.close()
    assert project.review_decisions() == {(a, 3): "approved"}


def test_saved_approvals_reach_approved_labels(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    press(grid, Qt.Key_A)
    press(grid, Qt.Key_Right)
    press(grid, Qt.Key_R)
    grid.save_button.click()
    assert {v: sorted(f) for v, f in project.approved_labels().items()} == {a: [3]}


def test_reopened_grid_shows_saved_decisions(qtbot, tmp_path):
    project, _a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    press(grid, Qt.Key_A)
    grid.close()
    again = open_grid(qtbot, Project.open(project.folder))
    assert _decisions(again) == ["approved", None, None, None]


def test_save_keeps_decisions_of_untouched_tiles(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    project.set_review_decision(a, 7, "approved")
    grid = open_grid(qtbot, project)
    press(grid, Qt.Key_R)  # tile 0 only
    grid.save_button.click()
    assert project.review_decisions() == {(a, 3): "rejected", (a, 7): "approved"}


def test_save_error_is_reported_in_the_status_label(qtbot, tmp_path, monkeypatch):
    project, _a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    press(grid, Qt.Key_A)

    def boom(*_args, **_kw):
        raise OSError("disk full")

    monkeypatch.setattr(project, "set_review_decision", boom)
    grid.save_button.click()
    assert "disk full" in grid.status_label.text()


def test_close_with_failing_save_reports_instead_of_raising(qtbot, tmp_path, monkeypatch):
    project, _a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    press(grid, Qt.Key_A)

    def boom(*_args, **_kw):
        raise OSError("disk full")

    monkeypatch.setattr(project, "set_review_decision", boom)
    grid.close()
    assert "disk full" in grid.status_label.text()


# -- reopen in the labeling window -------------------------------------------------------------------------------
def _windows():
    return [w for w in QApplication.topLevelWidgets() if isinstance(w, LabelingWindow) and w.isVisible()]


def _reopen_by_key(grid, qtbot, key=Qt.Key_E):
    press(grid, key)
    qtbot.waitUntil(lambda: len(_windows()) == 1)
    window = _windows()[0]
    qtbot.addWidget(window)
    return window


def test_e_key_opens_labeling_window_on_the_current_frame(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    _click_tile(grid, 1)
    assert _reopen_by_key(grid, qtbot).items == [(a, 7)]


def test_enter_key_opens_labeling_window(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    assert _reopen_by_key(grid, qtbot, Qt.Key_Return).items == [(a, 3)]


def test_relabel_button_opens_labeling_window_on_that_tile(qtbot, tmp_path):
    project, _a, b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    _act(grid, 3, "Relabel")
    qtbot.waitUntil(lambda: len(_windows()) == 1)
    window = _windows()[0]
    qtbot.addWidget(window)
    assert window.items == [(b, 5)]


def test_reopen_marks_the_tile_relabel(qtbot, tmp_path):
    project, _a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    _reopen_by_key(grid, qtbot)
    assert grid.tiles[0].decision == "relabel"


def test_reopen_overrides_an_earlier_approval(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    project.set_review_decision(a, 3, "approved")
    grid = open_grid(qtbot, project)
    _reopen_by_key(grid, qtbot)
    assert grid.tiles[0].decision == "relabel"


def test_relabel_decision_is_stored_on_save(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    _reopen_by_key(grid, qtbot)
    grid.save_button.click()
    assert project.review_decisions() == {(a, 3): "relabel"}


def _fix_swapped_frame(grid, qtbot, a):
    """Reopen frame 9 (eyes swapped), swap them back in the labeling window and close it. Returns the tile index."""
    i = _find(grid, a, 9)
    _click_tile(grid, i)
    window = _reopen_by_key(grid, qtbot)
    window.swap_eyes()
    window.close()
    return i


def test_tile_refreshes_after_the_labeling_window_closes_with_an_edit(qtbot, tmp_path):
    # Frame 9's eyes are swapped (flag). After the user swaps them back and closes the labeling window, the tile
    # reads the saved labels again and the flag is gone.
    project, a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    assert grid.tiles[_find(grid, a, 9)].flags
    i = _fix_swapped_frame(grid, qtbot, a)
    qtbot.waitUntil(lambda: grid.tiles[i].flags == [])


def test_refreshed_tile_stays_relabel_until_approved_again(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    i = _fix_swapped_frame(grid, qtbot, a)
    qtbot.waitUntil(lambda: grid.tiles[i].flags == [])
    assert grid.tiles[i].decision == "relabel"


def test_refresh_keeps_all_tiles(qtbot, tmp_path):
    project, a, b = make_project(tmp_path)
    grid = open_grid(qtbot, project)
    i = _fix_swapped_frame(grid, qtbot, a)
    qtbot.waitUntil(lambda: grid.tiles[i].flags == [])
    assert [(t.video_id, t.frame) for t in grid.tiles] == [(a, 3), (a, 7), (a, 9), (b, 5)]


# -- Review labels button on the Fine-tune tab -------------------------------------------------------------------
def _panel(qtbot, project, vid):
    window = MainWindow(project)
    qtbot.addWidget(window)
    workspace = window.finetune_workspace
    workspace.videos.set_current(vid)
    return workspace.selection_panel


def test_review_button_disabled_without_labels(qtbot, tmp_path):
    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([write_avi(tmp_path / "a.avi", n=20)])
    assert not _panel(qtbot, project, vid).review_button.isEnabled()


def test_review_button_enabled_with_labels(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    assert _panel(qtbot, project, a).review_button.isEnabled()


def test_review_button_enabled_when_only_another_video_has_labels(qtbot, tmp_path):
    project = Project.create(tmp_path / "proj")
    a, b = project.add_videos([write_avi(tmp_path / "a.avi", n=20), write_avi(tmp_path / "b.avi", n=20)])
    project.save_labels(b, {5: _pose()})
    assert _panel(qtbot, project, a).review_button.isEnabled()


def test_review_button_enables_after_labels_appear(qtbot, tmp_path):
    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([write_avi(tmp_path / "a.avi", n=20)])
    panel = _panel(qtbot, project, vid)
    project.save_labels(vid, {5: _pose()})
    panel.refresh()
    assert panel.review_button.isEnabled()


def test_review_button_opens_the_grid(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    panel = _panel(qtbot, project, a)
    panel.review_button.click()
    assert isinstance(panel.review_grid, ReviewGrid)
    qtbot.addWidget(panel.review_grid)
    assert panel.review_grid.isVisible()


def test_opened_grid_shows_the_project_labels(qtbot, tmp_path):
    project, a, b = make_project(tmp_path)
    panel = _panel(qtbot, project, a)
    panel.review_button.click()
    assert [(t.video_id, t.frame) for t in panel.review_grid.tiles] == [(a, 3), (a, 7), (a, 9), (b, 5)]


def test_review_button_again_reuses_the_open_grid(qtbot, tmp_path):
    project, a, _b = make_project(tmp_path)
    panel = _panel(qtbot, project, a)
    panel.review_button.click()
    first = panel.review_grid
    assert isinstance(first, ReviewGrid)
    panel.review_button.click()
    assert panel.review_grid is first
