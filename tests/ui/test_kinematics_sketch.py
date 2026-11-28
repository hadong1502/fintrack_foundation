"""Acceptance tests for ticket #22 (Kinematics: fish sketch with live highlighting), part of #16: what the sketch
draws as data (#16 user stories 12, 53-59, 63), directly and through a real main window.

Expected values come from the already-implemented evaluate() / example_pose() / read_pose_file(); nothing is
taken from the sketch itself. Tolerances: geometry compared with np.allclose(equal_nan=True) (the sketch passes the
evaluation's coordinates through unchanged, so only float noise is allowed); screen mapping is affine maths, so
1e-6 of the widget size."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from kinematics_pose_helpers import write_dlc

from fintrack.core import PoseTrack, Project
from fintrack.core.annotate_outputs import pose_table
from fintrack.core.kinematics import (
    KEYPOINT_NAMES,
    Definition,
    PoseFileEntry,
    VariableSet,
    evaluate,
    example_pose,
    read_pose_file,
)
from fintrack.ui.kinematics import DrawnItem, FishSketch

WAIT = 5000
FPS = 100.0
SB = KEYPOINT_NAMES.index("p_sb")
EYE_L = KEYPOINT_NAMES.index("p_eyeL")
EYE_R = KEYPOINT_NAMES.index("p_eyeR")
FAMILY = "theta[i] = angle(v_inv, p_t[i] - p_sb) for i = 1..9"
SIZE = 400


def vs(*rows: str) -> VariableSet:
    """The default definitions followed by one Definition per row."""
    return VariableSet(VariableSet.default().definitions + tuple(Definition(r) for r in rows))


def _rotate(xy: np.ndarray, about: np.ndarray, deg: float) -> np.ndarray:
    a = math.radians(deg)
    r = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return (xy - about) @ r.T + about


def moving_track(T: int = 4) -> PoseTrack:
    """Frame f: the example pose rotated by 15 f degrees about its swim bladder and shifted by (10 f, 5 f), so every
    frame has different poses and a non-vertical body axis. p_t6 of frame 2 is NaN."""
    base = example_pose().xy[0]
    xy = np.stack([_rotate(base, base[SB], 15.0 * f) + np.array([10.0 * f, 5.0 * f]) for f in range(T)])
    xy[2, KEYPOINT_NAMES.index("p_t6")] = np.nan
    return PoseTrack(frames=np.arange(T), xy=xy, likelihood=np.ones((T, len(KEYPOINT_NAMES))))


def write_track(path: Path, track: PoseTrack) -> Path:
    pose_table(track, "DLC_resnet50_demo").to_hdf(path, key="df_with_missing", format="table", mode="w")
    return path


def entry(path: Path, **kw) -> PoseFileEntry:
    kw.setdefault("source", "manual")
    kw.setdefault("fps", FPS)
    return PoseFileEntry(path=path, ticked=True, **kw)


def sketch_with(qtbot, variable_set: VariableSet, selected: str | None = None) -> FishSketch:
    sketch = FishSketch()
    qtbot.addWidget(sketch)
    sketch.resize(SIZE, SIZE)
    sketch.set_variable_set(variable_set)
    sketch.set_selected(selected)
    return sketch


def real_sketch(qtbot, tmp_path, variable_set: VariableSet, selected: str | None = None):
    path = write_track(tmp_path / "fishA.h5", moving_track())
    sketch = sketch_with(qtbot, variable_set, selected)
    sketch.set_entries([entry(path)])
    sketch.pose_box.setCurrentIndex(1)
    return sketch, path


def expected_items(variable_set, track, column, frame, fps=FPS):
    """The axis, then the evaluation's geometry for the column at the frame, deduplicated by (kind, label)."""
    ev = evaluate(variable_set, track, fps, geometry_frames=(frame,))
    axis = next(g for g in ev.geometry["v_ref"] if g.kind == "vector")
    out = [("axis", axis.xy[0], "v_ref")]
    seen = set()
    for g in ev.geometry.get(column, ()):
        if (g.kind, g.label) not in seen:
            seen.add((g.kind, g.label))
            out.append((g.kind, g.xy[0], g.label))
    return out


def assert_items(items: list[DrawnItem], expected) -> None:
    assert [(i.kind, i.label) for i in items] == [(k, label) for k, _, label in expected]
    for item, (_, xy, _) in zip(items, expected):
        assert np.allclose(item.xy, xy, equal_nan=True)


def kinds(sketch) -> list[str]:
    return [i.kind for i in sketch.drawn_items()]


# --- example pose, no files -------------------------------------------------------------------------------------


def test_pose_box_has_only_the_example_pose_when_no_file_is_ticked(qtbot):
    # #16 user story 53: the empty state shows an example pose
    sketch = sketch_with(qtbot, vs())
    assert sketch.pose_box.count() == 1


def test_example_pose_item_is_labelled_example_pose(qtbot):
    sketch = sketch_with(qtbot, vs())
    assert sketch.pose_box.itemText(0) == "Example pose"


def test_example_mode_shows_the_example_pose(qtbot):
    # #16 user story 53
    sketch = sketch_with(qtbot, vs())
    assert np.allclose(sketch.pose_xy(), example_pose().xy[0])


def test_example_mode_has_no_shown_frame(qtbot):
    sketch = sketch_with(qtbot, vs())
    assert sketch.shown_frame() is None


def test_reference_axis_is_drawn_when_nothing_is_selected(qtbot):
    # #16 user story 56: the reference axis is always shown
    sketch = sketch_with(qtbot, vs(), None)
    assert_items(sketch.drawn_items(), expected_items(vs(), example_pose(), "v_ref", 0)[:1])


def test_unknown_selection_draws_only_the_axis(qtbot):
    sketch = sketch_with(qtbot, vs(), "nonexistent")
    assert kinds(sketch) == ["axis"]


def test_erroring_row_draws_only_the_axis(qtbot):
    # #16 user story 59: a row with an error highlights nothing
    sketch = sketch_with(qtbot, vs("bad = p_t6 + p_sb"), "bad")
    assert kinds(sketch) == ["axis"]


def test_axis_goes_from_swim_bladder_up_to_the_eye_midpoint(qtbot):
    # #16 user story 56: v_ref is origin -> origin + v_ref; example pose: p_sb (200, 120), eyes at y = 100
    sketch = sketch_with(qtbot, vs(), None)
    assert np.allclose(sketch.drawn_items()[0].xy, [[200.0, 120.0], [200.0, 100.0]])


# --- family rows and the member spinner -------------------------------------------------------------------------


def test_member_spin_defaults_to_six_for_a_family(qtbot):
    # #16 user story 58: defaulting to tail6
    sketch = sketch_with(qtbot, vs(FAMILY), "theta")
    assert sketch.member_spin.value() == 6


def test_member_spin_is_enabled_for_a_family(qtbot):
    sketch = sketch_with(qtbot, vs(FAMILY), "theta")
    assert sketch.member_spin.isEnabled()


def test_member_spin_range_is_the_family_members(qtbot):
    sketch = sketch_with(qtbot, vs(FAMILY), "theta")
    assert (sketch.member_spin.minimum(), sketch.member_spin.maximum()) == (1, 9)


def test_member_spin_is_disabled_for_a_non_family_row(qtbot):
    sketch = sketch_with(qtbot, vs("d = lateral(p_t6, v_ref)"), "d")
    assert not sketch.member_spin.isEnabled()


def test_family_selection_draws_the_default_member_geometry(qtbot):
    # #16 user story 57: selecting a family highlights one member (default 6)
    sketch = sketch_with(qtbot, vs(FAMILY), "theta")
    assert_items(sketch.drawn_items(), expected_items(vs(FAMILY), example_pose(), "theta_6", 0))


def test_family_selection_draws_an_angle_item(qtbot):
    sketch = sketch_with(qtbot, vs(FAMILY), "theta")
    assert "angle" in kinds(sketch)


def test_family_selection_draws_vector_items(qtbot):
    sketch = sketch_with(qtbot, vs(FAMILY), "theta")
    assert "vector" in kinds(sketch)


def test_angle_item_sign_follows_the_evaluated_value(qtbot):
    # #16 user story 54: the arc direction shows the sign of the angle
    ev = evaluate(vs(FAMILY), example_pose(), FPS, geometry_frames=(0,))
    sketch = sketch_with(qtbot, vs(FAMILY), "theta")
    angle = next(i for i in sketch.drawn_items() if i.kind == "angle")
    assert angle.sign == int(np.sign(ev.traces["theta_6"][0]))


def test_changing_the_member_changes_the_drawn_geometry(qtbot):
    # #16 user story 57
    sketch = sketch_with(qtbot, vs(FAMILY), "theta")
    sketch.member_spin.setValue(3)
    assert_items(sketch.drawn_items(), expected_items(vs(FAMILY), example_pose(), "theta_3", 0))


def test_changing_the_member_changes_the_value_text(qtbot):
    sketch = sketch_with(qtbot, vs(FAMILY), "theta")
    sketch.member_spin.setValue(3)
    ev = evaluate(vs(FAMILY), example_pose(), FPS, geometry_frames=(0,))
    assert sketch.value_text() == f"theta_3 = {ev.traces['theta_3'][0]:.1f} deg"


def test_non_family_row_ignores_the_member_value(qtbot):
    # #16 user story 58: the spinner only matters for families
    rows = ("a = p_t6 - p_sb", "b = angle(v_inv, a)")
    sketch = sketch_with(qtbot, vs(*rows), "b")
    sketch.member_spin.setValue(3)
    assert_items(sketch.drawn_items(), expected_items(vs(*rows), example_pose(), "b", 0))


# --- non-family rows --------------------------------------------------------------------------------------------


def test_lateral_row_draws_a_projection_item(qtbot):
    # #16 user story 54
    sketch = sketch_with(qtbot, vs("d = lateral(p_t6, v_ref)", "e = dist(p_t6, v_ref)"), "d")
    assert "projection" in kinds(sketch)


def test_projection_item_is_dashed(qtbot):
    sketch = sketch_with(qtbot, vs("d = lateral(p_t6, v_ref)"), "d")
    proj = next(i for i in sketch.drawn_items() if i.kind == "projection")
    assert proj.dashed is True


def test_projection_item_has_a_right_angle_mark(qtbot):
    sketch = sketch_with(qtbot, vs("d = lateral(p_t6, v_ref)"), "d")
    proj = next(i for i in sketch.drawn_items() if i.kind == "projection")
    assert proj.right_angle_mark is True


def test_projection_geometry_matches_the_evaluation(qtbot):
    rows = ("d = lateral(p_t6, v_ref)", "e = dist(p_t6, v_ref)")
    sketch = sketch_with(qtbot, vs(*rows), "e")
    ev = evaluate(vs(*rows), example_pose(), FPS, geometry_frames=(0,))
    expected = next(g for g in ev.geometry["e"] if g.kind == "projection")
    proj = next(i for i in sketch.drawn_items() if i.kind == "projection")
    assert np.allclose(proj.xy, expected.xy[0])


def test_non_angle_items_have_sign_zero(qtbot):
    sketch = sketch_with(qtbot, vs("d = lateral(p_t6, v_ref)"), "d")
    assert {i.sign for i in sketch.drawn_items() if i.kind != "angle"} == {0}


def test_composite_rows_draw_the_evaluation_geometry(qtbot):
    # #16 user story 54: composite rows highlight their whole construction
    rows = ("a = p_t6 - p_sb", "b = angle(v_inv, a)")
    sketch = sketch_with(qtbot, vs(*rows), "b")
    assert_items(sketch.drawn_items(), expected_items(vs(*rows), example_pose(), "b", 0))


def test_repeated_keypoint_items_are_drawn_once(qtbot):
    # the evaluation repeats keypoint items per mention; the sketch dedupes by (kind, label)
    sketch = sketch_with(qtbot, vs("a = p_t6 - p_sb", "b = angle(v_inv, a)"), "b")
    pairs = [(i.kind, i.label) for i in sketch.drawn_items()]
    assert len(pairs) == len(set(pairs))


def test_changing_the_variable_set_redraws(qtbot):
    # #16 user story 59: highlighting follows the formula
    sketch = sketch_with(qtbot, vs("d = lateral(p_t6, v_ref)"), "d")
    sketch.set_variable_set(vs("d = angle(v_inv, p_t6 - p_sb)"))
    assert_items(sketch.drawn_items(), expected_items(vs("d = angle(v_inv, p_t6 - p_sb)"), example_pose(), "d", 0))


def test_selecting_none_after_a_row_leaves_only_the_axis(qtbot):
    sketch = sketch_with(qtbot, vs("d = lateral(p_t6, v_ref)"), "d")
    sketch.set_selected(None)
    assert kinds(sketch) == ["axis"]


# --- value text -------------------------------------------------------------------------------------------------


def test_value_text_for_theta_six_in_example_mode(qtbot):
    # #16 user story 12: the value at the shown frame is shown with its unit
    ev = evaluate(vs(FAMILY), example_pose(), FPS, geometry_frames=(0,))
    sketch = sketch_with(qtbot, vs(FAMILY), "theta")
    assert sketch.value_text() == f"theta_6 = {ev.traces['theta_6'][0]:.1f} {ev.units['theta_6']}"


def test_value_text_is_empty_when_nothing_is_selected(qtbot):
    assert sketch_with(qtbot, vs(), None).value_text() == ""


def test_value_text_omits_the_unit_for_a_dimensionless_value(qtbot):
    # unit "1" is left out, with no trailing space
    sketch = sketch_with(qtbot, vs("k = 2 * 3"), "k")
    assert sketch.value_text() == "k = 6.0"


def test_value_text_shows_nan_as_python_formats_it(qtbot, tmp_path):
    # frame 2 of the moving track has p_t6 = NaN
    sketch, _ = real_sketch(qtbot, tmp_path, vs("b = angle(v_inv, p_t6 - p_sb)"), "b")
    sketch.set_cursor_frame(2)
    assert sketch.value_text() == f"b = {float('nan'):.1f} deg"


def test_value_text_for_a_summary_column_shows_the_summary_value(qtbot, tmp_path):
    rows = ("b = angle(v_inv, p_t7 - p_sb)", "m = tmax(b)")
    sketch, path = real_sketch(qtbot, tmp_path, vs(*rows), "m")
    ev = evaluate(vs(*rows), read_pose_file(path, None), FPS, geometry_frames=(0,))
    assert sketch.value_text() == f"m = {ev.summaries['m']:.1f} {ev.units['m']}"


def test_value_text_follows_the_cursor_frame_in_real_mode(qtbot, tmp_path):
    rows = ("b = angle(v_inv, p_t7 - p_sb)",)
    sketch, path = real_sketch(qtbot, tmp_path, vs(*rows), "b")
    sketch.set_cursor_frame(3)
    ev = evaluate(vs(*rows), read_pose_file(path, None), FPS, geometry_frames=(3,))
    assert sketch.value_text() == f"b = {ev.traces['b'][3]:.1f} deg"


# --- pose box ---------------------------------------------------------------------------------------------------


def test_only_ticked_files_appear_in_the_pose_box(qtbot, tmp_path):
    # #16 user story 53
    a = write_track(tmp_path / "fishA.h5", moving_track())
    b = write_track(tmp_path / "fishB.h5", moving_track())
    sketch = sketch_with(qtbot, vs())
    sketch.set_entries([entry(a), PoseFileEntry(path=b, source="manual", fps=FPS, ticked=False)])
    assert sketch.pose_box.count() == 2


def test_pose_box_label_is_the_path_stem_without_a_video_id(qtbot, tmp_path):
    sketch = sketch_with(qtbot, vs())
    sketch.set_entries([entry(write_track(tmp_path / "fishA.h5", moving_track()))])
    assert sketch.pose_box.itemText(1) == "fishA"


def test_pose_box_label_is_the_video_id_when_there_is_one(qtbot, tmp_path):
    sketch = sketch_with(qtbot, vs())
    sketch.set_entries([entry(write_track(tmp_path / "fishA.h5", moving_track()), video_id="vid7")])
    assert sketch.pose_box.itemText(1) == "vid7"


def test_ticked_file_does_not_switch_away_from_the_example_pose(qtbot, tmp_path):
    # the example pose stays the default until the user picks a file
    sketch = sketch_with(qtbot, vs())
    sketch.set_entries([entry(write_track(tmp_path / "fishA.h5", moving_track()))])
    assert sketch.shown_frame() is None


# --- real pose mode ---------------------------------------------------------------------------------------------


def test_real_mode_shows_the_first_track_frame_before_any_cursor_move(qtbot, tmp_path):
    sketch, path = real_sketch(qtbot, tmp_path, vs())
    assert np.allclose(sketch.pose_xy(), read_pose_file(path, None).xy[0], equal_nan=True)


def test_real_mode_shown_frame_starts_at_the_first_track_frame(qtbot, tmp_path):
    sketch, _ = real_sketch(qtbot, tmp_path, vs())
    assert sketch.shown_frame() == 0


def test_cursor_frame_selects_the_pose(qtbot, tmp_path):
    # #16 user story 63: the sketch follows the trace cursor
    sketch, path = real_sketch(qtbot, tmp_path, vs())
    sketch.set_cursor_frame(3)
    assert np.allclose(sketch.pose_xy(), read_pose_file(path, None).xy[3], equal_nan=True)


def test_cursor_frame_is_the_shown_frame(qtbot, tmp_path):
    sketch, _ = real_sketch(qtbot, tmp_path, vs())
    sketch.set_cursor_frame(2)
    assert sketch.shown_frame() == 2


def test_cursor_past_the_end_shows_the_last_frame(qtbot, tmp_path):
    sketch, _ = real_sketch(qtbot, tmp_path, vs())
    sketch.set_cursor_frame(99)
    assert sketch.shown_frame() == 3


def test_cursor_past_the_end_shows_the_last_pose(qtbot, tmp_path):
    sketch, path = real_sketch(qtbot, tmp_path, vs())
    sketch.set_cursor_frame(99)
    assert np.allclose(sketch.pose_xy(), read_pose_file(path, None).xy[3], equal_nan=True)


def test_cursor_before_the_start_shows_the_first_frame(qtbot, tmp_path):
    sketch, _ = real_sketch(qtbot, tmp_path, vs())
    sketch.set_cursor_frame(2)
    sketch.set_cursor_frame(-5)
    assert sketch.shown_frame() == 0


def test_real_mode_geometry_is_taken_at_the_cursor_frame(qtbot, tmp_path):
    # #16 user story 57: the highlight is the evaluation's geometry at the shown frame
    sketch, path = real_sketch(qtbot, tmp_path, vs(FAMILY), "theta")
    sketch.set_cursor_frame(3)
    assert_items(sketch.drawn_items(), expected_items(vs(FAMILY), read_pose_file(path, None), "theta_6", 3))


def test_real_mode_angle_sign_follows_the_value_at_the_frame(qtbot, tmp_path):
    sketch, path = real_sketch(qtbot, tmp_path, vs(FAMILY), "theta")
    sketch.set_cursor_frame(3)
    ev = evaluate(vs(FAMILY), read_pose_file(path, None), FPS, geometry_frames=(3,))
    angle = next(i for i in sketch.drawn_items() if i.kind == "angle")
    assert angle.sign == int(np.sign(ev.traces["theta_6"][3]))


def test_likelihood_cutoff_is_applied_to_the_real_pose(qtbot, tmp_path):
    track = moving_track()
    track.likelihood[0, KEYPOINT_NAMES.index("p_t3")] = 0.2
    path = write_track(tmp_path / "fishA.h5", track)
    sketch = sketch_with(qtbot, vs())
    sketch.set_entries([entry(path, likelihood_cutoff=0.5)])
    sketch.pose_box.setCurrentIndex(1)
    assert np.allclose(sketch.pose_xy(), read_pose_file(path, 0.5).xy[0], equal_nan=True)


def test_choosing_the_example_pose_again_returns_to_example_mode(qtbot, tmp_path):
    sketch, _ = real_sketch(qtbot, tmp_path, vs())
    sketch.pose_box.setCurrentIndex(0)
    assert np.allclose(sketch.pose_xy(), example_pose().xy[0])


# --- body frame -------------------------------------------------------------------------------------------------


def test_swim_bladder_is_at_the_widget_centre_in_example_mode(qtbot):
    # #16 user story 55: body frame, swim bladder at the centre
    sketch = sketch_with(qtbot, vs())
    centre = np.array([sketch.width() / 2, sketch.height() / 2])
    assert np.allclose(sketch.to_screen(sketch.pose_xy()[SB]), centre, atol=1e-6 * SIZE)


def test_eye_midpoint_is_straight_above_the_centre_in_example_mode(qtbot):
    sketch = sketch_with(qtbot, vs())
    mid = sketch.pose_xy()[[EYE_L, EYE_R]].mean(axis=0)
    assert sketch.to_screen(mid)[0] == pytest.approx(sketch.width() / 2, abs=1e-6 * SIZE)


def test_eye_midpoint_is_higher_on_screen_than_the_centre_in_example_mode(qtbot):
    sketch = sketch_with(qtbot, vs())
    mid = sketch.pose_xy()[[EYE_L, EYE_R]].mean(axis=0)
    assert sketch.to_screen(mid)[1] < sketch.height() / 2


def test_swim_bladder_is_at_the_widget_centre_in_real_mode(qtbot, tmp_path):
    sketch, _ = real_sketch(qtbot, tmp_path, vs())
    sketch.set_cursor_frame(3)  # a rotated, shifted pose
    centre = np.array([sketch.width() / 2, sketch.height() / 2])
    assert np.allclose(sketch.to_screen(sketch.pose_xy()[SB]), centre, atol=1e-6 * SIZE)


def test_eye_midpoint_is_straight_above_the_centre_in_real_mode(qtbot, tmp_path):
    # the pose at frame 3 is rotated by 45 degrees: the body frame undoes it
    sketch, _ = real_sketch(qtbot, tmp_path, vs())
    sketch.set_cursor_frame(3)
    mid = sketch.pose_xy()[[EYE_L, EYE_R]].mean(axis=0)
    assert sketch.to_screen(mid)[0] == pytest.approx(sketch.width() / 2, abs=1e-6 * SIZE)


def test_eye_midpoint_is_higher_on_screen_than_the_centre_in_real_mode(qtbot, tmp_path):
    sketch, _ = real_sketch(qtbot, tmp_path, vs())
    sketch.set_cursor_frame(3)
    mid = sketch.pose_xy()[[EYE_L, EYE_R]].mean(axis=0)
    assert sketch.to_screen(mid)[1] < sketch.height() / 2


def test_to_screen_maps_an_array_of_points(qtbot):
    # (..., 2) in, (..., 2) out
    sketch = sketch_with(qtbot, vs())
    assert sketch.to_screen(sketch.pose_xy()).shape == (12, 2)


# --- through a real main window ---------------------------------------------------------------------------------


def _tab(qtbot, tmp_path):
    from fintrack.ui import MainWindow

    window = MainWindow(Project.create(tmp_path / "p"))
    qtbot.addWidget(window)
    tab = window.kinematics_tab
    tab.files_panel.ask_fps = lambda p: 100.0
    return tab


def _tab_with_ticked_file(qtbot, tmp_path):
    tab = _tab(qtbot, tmp_path)
    path = write_dlc(tmp_path / "fishA.h5")
    tab.files_panel.add_files([path])
    tab.files_panel.set_ticked(path, True)
    return tab, path


def test_tab_sketch_is_a_fish_sketch(qtbot, tmp_path):
    # #16 user story 53: the middle region of the tab is the fish sketch
    assert isinstance(_tab(qtbot, tmp_path).sketch, FishSketch)


def test_selecting_a_row_highlights_it_in_the_sketch(qtbot, tmp_path):
    # #16 user story 59: the sketch follows the table's selection
    tab = _tab(qtbot, tmp_path)
    row = tab.table.add_row("d = lateral(p_t6, v_ref)")
    tab.table.check_now()
    tab.table.select_row(row)
    qtbot.waitUntil(lambda: "projection" in kinds(tab.sketch), timeout=WAIT)


def test_typing_a_formula_updates_the_sketch(qtbot, tmp_path):
    # #16 user story 59: highlighting follows the formula after the typing pause
    tab = _tab(qtbot, tmp_path)
    row = tab.table.add_row("d = lateral(p_t6, v_ref)")
    tab.table.check_now()
    tab.table.select_row(row)
    qtbot.waitUntil(lambda: "projection" in kinds(tab.sketch), timeout=WAIT)
    tab.table.set_row_text(row, "d = angle(v_inv, p_t6 - p_sb)")
    tab.table.check_now()
    qtbot.waitUntil(lambda: "angle" in kinds(tab.sketch), timeout=WAIT)


def test_ticking_a_file_adds_a_pose_box_item(qtbot, tmp_path):
    # #16 user story 53
    tab, _ = _tab_with_ticked_file(qtbot, tmp_path)
    qtbot.waitUntil(lambda: tab.sketch.pose_box.count() == 2, timeout=WAIT)


def test_unticking_a_file_removes_its_pose_box_item(qtbot, tmp_path):
    tab, path = _tab_with_ticked_file(qtbot, tmp_path)
    qtbot.waitUntil(lambda: tab.sketch.pose_box.count() == 2, timeout=WAIT)
    tab.files_panel.set_ticked(path, False)
    qtbot.waitUntil(lambda: tab.sketch.pose_box.count() == 1, timeout=WAIT)


def test_cursor_move_shows_that_frame_in_real_mode(qtbot, tmp_path):
    # #16 user story 63: the sketch follows the trace cursor
    tab, _ = _tab_with_ticked_file(qtbot, tmp_path)
    qtbot.waitUntil(lambda: tab.sketch.pose_box.count() == 2, timeout=WAIT)
    tab.sketch.pose_box.setCurrentIndex(1)
    tab.plot.cursorMoved.emit(3)
    assert tab.sketch.shown_frame() == 3


def test_cursor_move_shows_that_pose_in_real_mode(qtbot, tmp_path):
    tab, path = _tab_with_ticked_file(qtbot, tmp_path)
    qtbot.waitUntil(lambda: tab.sketch.pose_box.count() == 2, timeout=WAIT)
    tab.sketch.pose_box.setCurrentIndex(1)
    tab.plot.cursorMoved.emit(3)
    assert np.allclose(tab.sketch.pose_xy(), read_pose_file(path, None).xy[3], equal_nan=True)


def test_cursor_move_leaves_example_mode_unchanged(qtbot, tmp_path):
    tab = _tab(qtbot, tmp_path)
    tab.plot.cursorMoved.emit(3)
    assert tab.sketch.shown_frame() is None
