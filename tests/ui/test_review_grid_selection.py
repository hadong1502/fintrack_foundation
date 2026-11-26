"""Round-2 R2-3 (#1): bulk selection in the review grid. Click selects one tile (and makes it current), Ctrl+click
toggles a tile, Shift+click selects the range from the current tile in display order, "Select all" /
"Clear selection" buttons. Approve / Reject / Relabel (buttons, A / R keys) act on every selected tile; E / Enter
reopens only the current tile. Decisions stay in memory until Save. Seams: selected_indices(), select(indices).

Project (from test_review_grid.make_project with 4 extra clean frames): video "a" frames 3, 7, 9, 10, 11, 12, 13 and
video "b" frame 5 -> 8 tiles in display order a3 a7 a9 a10 a11 a12 a13 b5.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from test_review_grid import _decisions, _windows, make_project, open_grid, press

N_TILES = 8


def _click(grid, i, modifier=Qt.NoModifier):
    tile = grid.tiles[i]
    QTest.mouseClick(tile, Qt.LeftButton, modifier, tile.rect().center())


def _grid(qtbot, tmp_path):
    project, a, b = make_project(tmp_path, n_clean_extra=4)
    grid = open_grid(qtbot, project)
    assert len(grid.tiles) == N_TILES
    return project, a, b, grid


def test_a_click_selects_only_that_tile_and_makes_it_current(qtbot, tmp_path):
    *_, grid = _grid(qtbot, tmp_path)
    _click(grid, 2)
    _click(grid, 4)
    assert (grid.selected_indices(), grid.current) == ([4], 4)


def test_ctrl_click_adds_tiles_and_approve_acts_on_all_of_them(qtbot, tmp_path):
    *_, grid = _grid(qtbot, tmp_path)
    _click(grid, 1)
    _click(grid, 5, Qt.ControlModifier)
    assert grid.selected_indices() == [1, 5]
    grid.approve_button.click()
    assert _decisions(grid) == [None, "approved", None, None, None, "approved", None, None]


def test_ctrl_click_on_a_selected_tile_removes_it(qtbot, tmp_path):
    *_, grid = _grid(qtbot, tmp_path)
    _click(grid, 1)
    _click(grid, 3, Qt.ControlModifier)
    _click(grid, 6, Qt.ControlModifier)
    _click(grid, 3, Qt.ControlModifier)
    assert grid.selected_indices() == [1, 6]


def test_shift_click_selects_the_range_from_the_current_tile(qtbot, tmp_path):
    *_, grid = _grid(qtbot, tmp_path)
    _click(grid, 2)
    _click(grid, 5, Qt.ShiftModifier)
    assert grid.selected_indices() == [2, 3, 4, 5]


def test_shift_click_before_the_current_tile_selects_backwards(qtbot, tmp_path):
    *_, grid = _grid(qtbot, tmp_path)
    _click(grid, 6)
    _click(grid, 3, Qt.ShiftModifier)
    assert grid.selected_indices() == [3, 4, 5, 6]


def test_select_all_then_reject_rejects_every_tile(qtbot, tmp_path):
    *_, grid = _grid(qtbot, tmp_path)
    grid.select_all_button.click()
    assert grid.selected_indices() == list(range(N_TILES))
    grid.reject_button.click()
    assert _decisions(grid) == ["rejected"] * N_TILES


def test_clear_selection_empties_the_selection(qtbot, tmp_path):
    *_, grid = _grid(qtbot, tmp_path)
    grid.select_all_button.click()
    grid.clear_selection_button.click()
    assert grid.selected_indices() == []


def test_select_seam_sets_the_selection_in_display_order(qtbot, tmp_path):
    *_, grid = _grid(qtbot, tmp_path)
    grid.select([6, 0, 3])
    assert grid.selected_indices() == [0, 3, 6]


def test_a_key_with_three_selected_approves_three(qtbot, tmp_path):
    *_, grid = _grid(qtbot, tmp_path)
    grid.select([0, 2, 7])
    press(grid, Qt.Key_A)
    assert _decisions(grid) == ["approved", None, "approved", None, None, None, None, "approved"]


def test_r_key_with_a_range_rejects_the_range(qtbot, tmp_path):
    *_, grid = _grid(qtbot, tmp_path)
    _click(grid, 1)
    _click(grid, 3, Qt.ShiftModifier)
    press(grid, Qt.Key_R)
    assert _decisions(grid) == [None, "rejected", "rejected", "rejected", None, None, None, None]


def test_relabel_button_marks_every_selected_tile(qtbot, tmp_path):
    *_, grid = _grid(qtbot, tmp_path)
    grid.select([1, 4])
    grid.relabel_button.click()
    assert _decisions(grid) == [None, "relabel", None, None, "relabel", None, None, None]


def test_status_says_how_many_frames_were_decided(qtbot, tmp_path):
    *_, grid = _grid(qtbot, tmp_path)
    grid.select([0, 1, 2, 3, 4, 5])
    grid.approve_button.click()
    assert grid.status_label.text() == "Approved 6 frames."


def test_e_key_reopens_only_the_current_tile(qtbot, tmp_path):
    _project, a, _b, grid = _grid(qtbot, tmp_path)
    _click(grid, 1)
    _click(grid, 4, Qt.ControlModifier)  # current is now tile 4 (a11); tile 1 stays selected
    press(grid, Qt.Key_E)
    qtbot.waitUntil(lambda: len(_windows()) == 1)
    window = _windows()[0]
    qtbot.addWidget(window)
    assert (window.items, _decisions(grid)) == ([(a, 11)], [None, None, None, None, "relabel", None, None, None])


def test_single_tile_actions_behave_as_before(qtbot, tmp_path):
    *_, grid = _grid(qtbot, tmp_path)
    _click(grid, 2)
    press(grid, Qt.Key_A)
    press(grid, Qt.Key_Right)
    press(grid, Qt.Key_R)
    assert _decisions(grid) == [None, None, "approved", "rejected", None, None, None, None]


def test_bulk_decisions_are_kept_in_memory_until_save(qtbot, tmp_path):
    project, a, b, grid = _grid(qtbot, tmp_path)
    grid.select([0, 7])
    grid.approve_button.click()
    assert project.review_decisions() == {}
    grid.save_button.click()
    assert project.review_decisions() == {(a, 3): "approved", (b, 5): "approved"}


def test_bulk_approvals_reach_approved_labels(qtbot, tmp_path):
    project, a, b, grid = _grid(qtbot, tmp_path)
    grid.select([1, 7])
    press(grid, Qt.Key_A)
    grid.save_button.click()
    approved = project.approved_labels()
    assert {v: sorted(frames) for v, frames in approved.items()} == {a: [7], b: [5]}


def test_selected_tiles_are_marked_differently_from_the_flag_border(qtbot, tmp_path):
    # Tile 3 (a10) is clean. Selected, its picture differs from unselected; the corner pixel (1, 1), which carries the
    # QC-flag border colour, stays as it was: the selection mark is not the flag border.
    *_, grid = _grid(qtbot, tmp_path)
    grid.select([])
    QApplication.processEvents()
    before = grid.tiles[3].grab().toImage()
    grid.select([3])
    QApplication.processEvents()
    after = grid.tiles[3].grab().toImage()
    assert (after != before, after.pixelColor(1, 1) == before.pixelColor(1, 1)) == (True, True)


def test_readme_describes_bulk_selection():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")
    assert all(phrase in text for phrase in ("## Review labels", "Ctrl+click", "Shift+click", "Select all"))
