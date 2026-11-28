"""#16 UX round, package P2: the fish sketch's zoom, side key, hover, colours, labels and group variables
(.devflow/runs/iss-16-ux-round.md, "Package P2").

Expected values come from evaluate() / example_pose() and from the UX decisions (key texts, label wording, roles);
nothing is taken from the sketch itself. Screen positions are affine maths, so 1e-6 of the widget size is allowed;
zoom factors are compared with pytest.approx defaults."""

from __future__ import annotations

import statistics
import time

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QAbstractButton, QApplication, QLabel

from fintrack.core import PoseTrack
from fintrack.core.annotate_outputs import pose_table
from fintrack.core.kinematics import KEYPOINT_NAMES, Definition, PoseFileEntry, VariableSet, evaluate, example_pose
from fintrack.ui.kinematics import FishSketch
from fintrack.ui.kinematics import sketch as sketch_module

FPS = 100.0
SIZE = 400
SB = KEYPOINT_NAMES.index("p_sb")
EYE_L = KEYPOINT_NAMES.index("p_eyeL")
EYE_R = KEYPOINT_NAMES.index("p_eyeR")
T = {k: KEYPOINT_NAMES.index(f"p_t{k}") for k in range(1, 10)}
THETA = "theta[i] = angle(v_inv, p_t[i] - p_sb) for i = 1..9"
PHI = "phi[i] = angle(p_t[i-1] - p_t[i-2], p_t[i] - p_t[i-1]) for i = 1..9"
THETA_MID = "theta_mid = mean(theta[4..6])"
PHI_TOT = "Phi_tot = sum(phi[2..9])"
LATERAL = "d = lateral(p_t6, v_ref)"


def vs(*rows: str) -> VariableSet:
    return VariableSet(VariableSet.default().definitions + tuple(Definition(r) for r in rows))


def make(qtbot, variable_set: VariableSet | None = None, selected: str | None = None) -> FishSketch:
    sketch = FishSketch()
    qtbot.addWidget(sketch)
    sketch.resize(SIZE, SIZE)
    sketch.set_variable_set(variable_set or vs())
    sketch.set_selected(selected)
    return sketch


def screen(sketch, xy) -> QPointF:
    p = sketch.to_screen(np.asarray(xy, dtype=float))
    return QPointF(float(p[0]), float(p[1]))


def centre(sketch) -> np.ndarray:
    return np.array([sketch.width() / 2.0, sketch.height() / 2.0])


def send_mouse(widget, kind, pos: QPointF, button=Qt.LeftButton, buttons=Qt.LeftButton) -> None:
    event = QMouseEvent(kind, pos, widget.mapToGlobal(pos), button, buttons, Qt.NoModifier)
    QApplication.sendEvent(widget, event)


def send_wheel(widget, pos: QPointF, steps: int) -> None:
    event = QWheelEvent(
        pos, widget.mapToGlobal(pos), QPoint(0, 0), QPoint(0, 120 * steps), Qt.NoButton, Qt.NoModifier,
        Qt.NoScrollPhase, False,
    )
    QApplication.sendEvent(widget, event)


# --- zoom and pan -----------------------------------------------------------------------------------------------


def test_zoom_starts_at_fit(qtbot):
    assert make(qtbot).zoom() == pytest.approx(1.0)


def test_zoom_in_enlarges_and_zoom_out_shrinks(qtbot):
    sketch = make(qtbot)
    sketch.zoom_in()
    bigger = sketch.zoom()
    sketch.zoom_out()
    sketch.zoom_out()
    assert bigger > 1.0 > sketch.zoom()


def test_zoom_in_scales_screen_distances_about_the_centre(qtbot):
    sketch = make(qtbot)
    tip = example_pose().xy[0][T[9]]
    before = np.hypot(*(sketch.to_screen(tip) - centre(sketch)))
    sketch.zoom_in()
    after = np.hypot(*(sketch.to_screen(tip) - centre(sketch)))
    assert after / before == pytest.approx(sketch.zoom())


def test_swim_bladder_stays_at_the_centre_when_zooming_with_the_buttons(qtbot):
    sketch = make(qtbot)
    sketch.zoom_in()
    assert np.allclose(sketch.to_screen(example_pose().xy[0][SB]), centre(sketch), atol=1e-6 * SIZE)


def test_plus_minus_and_fit_buttons_are_on_the_sketch(qtbot):
    sketch = make(qtbot)
    texts = {b.text() for b in sketch.findChildren(QAbstractButton)}
    assert {"+", "−", "Fit"} <= texts


def test_plus_button_zooms_in(qtbot):
    sketch = make(qtbot)
    plus = next(b for b in sketch.findChildren(QAbstractButton) if b.text() == "+")
    plus.click()
    assert sketch.zoom() > 1.0


def test_fit_button_returns_to_the_fitted_view(qtbot):
    sketch = make(qtbot)
    sketch.zoom_in()
    send_mouse(sketch, QEvent.MouseButtonPress, QPointF(150, 300))
    send_mouse(sketch, QEvent.MouseMove, QPointF(190, 330))
    send_mouse(sketch, QEvent.MouseButtonRelease, QPointF(190, 330), buttons=Qt.NoButton)
    next(b for b in sketch.findChildren(QAbstractButton) if b.text() == "Fit").click()
    assert sketch.zoom() == pytest.approx(1.0)
    assert np.allclose(sketch.to_screen(example_pose().xy[0][SB]), centre(sketch), atol=1e-6 * SIZE)


def test_wheel_zooms_around_the_pointer(qtbot):
    sketch = make(qtbot)
    tip = example_pose().xy[0][T[9]]
    at = screen(sketch, tip)
    send_wheel(sketch, at, 2)
    assert sketch.zoom() > 1.0
    assert np.allclose(sketch.to_screen(tip), [at.x(), at.y()], atol=1e-6 * SIZE)


def test_wheel_back_zooms_out(qtbot):
    sketch = make(qtbot)
    send_wheel(sketch, QPointF(200, 250), -1)
    assert sketch.zoom() < 1.0


def test_drag_pans_the_view(qtbot):
    sketch = make(qtbot)
    send_mouse(sketch, QEvent.MouseButtonPress, QPointF(150, 300))
    send_mouse(sketch, QEvent.MouseMove, QPointF(180, 320))
    send_mouse(sketch, QEvent.MouseButtonRelease, QPointF(180, 320), buttons=Qt.NoButton)
    assert np.allclose(sketch.to_screen(example_pose().xy[0][SB]), centre(sketch) + [30, 20], atol=1e-6 * SIZE)


def test_double_click_fits(qtbot):
    sketch = make(qtbot)
    sketch.zoom_in()
    send_mouse(sketch, QEvent.MouseButtonDblClick, QPointF(200, 300))
    assert sketch.zoom() == pytest.approx(1.0)


def test_fit_method_resets_zoom_and_pan(qtbot):
    sketch = make(qtbot)
    send_wheel(sketch, QPointF(100, 300), 3)
    sketch.fit()
    assert np.allclose(sketch.to_screen(example_pose().xy[0][SB]), centre(sketch), atol=1e-6 * SIZE)


# --- side key ---------------------------------------------------------------------------------------------------


def test_key_lists_the_symbols(qtbot):
    symbols = [s for s, _ in make(qtbot).key_entries()]
    for wanted in ("p_sb", "p_eyeL", "p_eyeR", "p_t1…p_t9", "p_t[0]", "p_t[-1]", "origin", "v_ref", "v_inv"):
        assert wanted in symbols


@pytest.mark.parametrize(
    "symbol, words",
    [
        ("p_sb", "swim bladder"),
        ("p_eyeL", "left eye"),
        ("p_eyeR", "right eye"),
        ("p_t1…p_t9", "head to tip"),
        ("p_t[0]", "p_sb"),
        ("p_t[-1]", "in front of the swim bladder"),
        ("origin", "reference frame"),
        ("v_ref", "reference frame"),
        ("v_inv", "reference frame"),
    ],
)
def test_key_meanings(qtbot, symbol, words):
    meaning = dict(make(qtbot).key_entries())[symbol]
    assert words in meaning


def test_key_p_t_minus_one_says_p_sb_minus_v_inv(qtbot):
    assert "p_sb − v_inv" in dict(make(qtbot).key_entries())["p_t[-1]"]


def test_key_sits_inside_the_widget(qtbot):
    sketch = make(qtbot)
    rect = sketch.key_rect("p_sb")
    assert sketch.rect().contains(rect.toRect())


# --- hover --------------------------------------------------------------------------------------------------------


def test_hover_on_the_swim_bladder_names_it(qtbot):
    sketch = make(qtbot)
    assert sketch.hover_at(screen(sketch, example_pose().xy[0][SB])) == "p_sb"


def test_hover_tooltip_gives_name_and_meaning(qtbot):
    sketch = make(qtbot)
    pos = screen(sketch, example_pose().xy[0][SB])
    assert sketch.tooltip_at(pos).startswith("p_sb – swim bladder")


def test_hover_on_a_keypoint_highlights_its_key_entry(qtbot):
    sketch = make(qtbot)
    sketch.hover_at(screen(sketch, example_pose().xy[0][EYE_L]))
    assert sketch.highlighted_key() == "p_eyeL"


def test_hover_on_a_tail_point_highlights_the_tail_entry(qtbot):
    sketch = make(qtbot)
    assert sketch.hover_at(screen(sketch, example_pose().xy[0][T[4]])) == "p_t4"
    assert sketch.highlighted_key() == "p_t1…p_t9"


def test_hover_on_empty_space_names_nothing(qtbot):
    sketch = make(qtbot)
    sketch.hover_at(screen(sketch, example_pose().xy[0][SB]))
    assert sketch.hover_at(QPointF(SIZE - 3, SIZE - 3)) is None
    assert sketch.highlighted_key() is None


def test_hover_on_the_v_ref_arrow_names_v_ref(qtbot):
    sketch = make(qtbot)
    pose = example_pose().xy[0]
    tip = pose[[EYE_L, EYE_R]].mean(axis=0)
    point = screen(sketch, pose[SB] + 0.5 * (tip - pose[SB]))
    assert sketch.hover_at(point) == "v_ref"
    assert sketch.highlighted_key() == "v_ref"


def test_hover_on_the_axis_behind_the_swim_bladder_names_v_inv(qtbot):
    # the axis line continues behind the swim bladder (screen-down) along v_inv; the example tail bends away from it
    sketch = make(qtbot)
    c = centre(sketch)
    assert sketch.hover_at(QPointF(c[0], c[1] + 60)) == "v_inv"


def test_hover_on_a_selected_vector_names_it(qtbot):
    sketch = make(qtbot, vs(THETA), "theta")
    pose = example_pose().xy[0]
    mid = screen(sketch, (pose[SB] + pose[T[6]]) / 2)
    assert sketch.hover_at(mid) == "p_t6 - p_sb"


def test_hover_finds_the_value_arc(qtbot):
    sketch = make(qtbot, vs(THETA), "theta")
    pose = example_pose().xy[0]
    c = sketch.to_screen(pose[SB])
    down = sketch.to_screen(pose[SB] + (pose[SB] - pose[[EYE_L, EYE_R]].mean(axis=0)))
    to_t6 = sketch.to_screen(pose[T[6]])
    d = (down - c) / np.hypot(*(down - c)) + (to_t6 - c) / np.hypot(*(to_t6 - c))
    d /= np.hypot(*d)
    names = {sketch.hover_at(QPointF(*(c + r * d))) for r in range(8, 90)}
    assert "theta_6" in names


def test_hover_tooltip_for_the_value_names_the_selected_variable(qtbot):
    sketch = make(qtbot, vs(LATERAL), "d")
    proj = next(i for i in sketch.drawn_items() if i.kind == "projection")
    tip = sketch.tooltip_at(screen(sketch, proj.xy.mean(axis=0)))
    assert tip is not None and tip.startswith("d – ")


def test_hover_on_a_key_entry_highlights_it(qtbot):
    sketch = make(qtbot)
    sketch.hover_at(sketch.key_rect("v_ref").center())
    assert sketch.highlighted_key() == "v_ref"


def test_hover_on_the_tail_key_entry_highlights_the_tail_points_on_the_fish(qtbot):
    sketch = make(qtbot)
    sketch.hover_at(sketch.key_rect("p_t1…p_t9").center())
    assert {f"p_t{k}" for k in range(1, 10)} <= set(sketch.highlighted_on_fish())


def test_hover_on_the_swim_bladder_key_entry_highlights_the_swim_bladder(qtbot):
    sketch = make(qtbot)
    sketch.hover_at(sketch.key_rect("p_sb").center())
    assert "p_sb" in sketch.highlighted_on_fish()


def test_mouse_move_hovers(qtbot):
    sketch = make(qtbot)
    sketch.show()
    send_mouse(sketch, QEvent.MouseMove, screen(sketch, example_pose().xy[0][SB]), Qt.NoButton, Qt.NoButton)
    assert sketch.highlighted_key() == "p_sb"


# --- roles and colours ------------------------------------------------------------------------------------------


def test_axis_has_the_reference_role(qtbot):
    assert [i.role for i in make(qtbot).drawn_items()] == ["reference"]


def test_family_member_value_arc_has_the_value_role(qtbot):
    items = make(qtbot, vs(THETA), "theta").drawn_items()
    assert next(i for i in items if i.label == "theta_6").role == "value"


def test_pieces_the_formula_names_are_components(qtbot):
    items = make(qtbot, vs(THETA), "theta").drawn_items()
    roles = {(i.kind, i.label): i.role for i in items}
    assert [roles[("vector", "p_t[i] - p_sb")], roles[("vector", "v_inv")], roles[("point", "p_t6")]] == ["component"] * 3


def test_reference_frame_pieces_the_formula_does_not_name_stay_reference(qtbot):
    # theta uses v_inv; v_inv is built from v_ref, which the formula doesn't name: it is drawn as reference frame
    items = make(qtbot, vs(THETA), "theta").drawn_items()
    assert next(i for i in items if i.kind == "vector" and i.label == "v_ref").role == "reference"


def test_every_drawn_item_has_one_of_the_three_roles(qtbot):
    items = make(qtbot, vs(THETA, THETA_MID), "theta_mid").drawn_items()
    assert {i.role for i in items} <= {"reference", "component", "value"}


def test_exactly_one_value_item(qtbot):
    items = make(qtbot, vs(LATERAL), "d").drawn_items()
    assert [i.label for i in items if i.role == "value"] == ["d"]


def test_role_colours_follow_the_ux_decision():
    colors = sketch_module.ROLE_COLORS
    ref, comp, value = (QColor(colors[r]) for r in ("reference", "component", "value"))
    assert ref.lightness() < 60  # near-black
    assert value.red() > 2 * max(value.green(), value.blue()) and value.lightness() < 110  # strong dark red
    assert comp.red() > comp.green() and comp.lightness() > value.lightness() + 60  # light red


def test_body_colour_is_light_grey():
    body = QColor(sketch_module.BODY_COLOR)
    assert abs(body.red() - body.green()) < 12 and abs(body.green() - body.blue()) < 12 and body.lightness() > 150


# --- labels -----------------------------------------------------------------------------------------------------


def test_nothing_selected_writes_no_labels_on_the_fish(qtbot):
    # keypoint names and the reference frame live in the key, not on the fish
    assert make(qtbot).label_texts() == []


def test_selected_variable_value_is_labelled(qtbot):
    sketch = make(qtbot, vs(THETA), "theta")
    assert sketch.value_text() in sketch.label_texts()


def test_keypoint_names_are_not_written_on_the_fish(qtbot):
    texts = make(qtbot, vs(THETA), "theta").label_texts()
    assert not any(t in KEYPOINT_NAMES for t in texts)


def test_label_rects_match_label_texts(qtbot):
    sketch = make(qtbot, vs(THETA), "theta")
    assert len(sketch.label_rects()) == len(sketch.label_texts()) > 0


def _overlaps(rects) -> list:
    return [(a, b) for i, a in enumerate(rects) for b in rects[i + 1 :] if a.intersects(b)]


@pytest.mark.parametrize(
    "rows, selected",
    [((THETA,), "theta"), ((LATERAL,), "d"), (("a = p_t6 - p_sb", "b = angle(v_inv, a)"), "b"),
     ((THETA, THETA_MID), "theta_mid"), ((PHI, PHI_TOT), "Phi_tot")],
)
def test_labels_never_overlap(qtbot, rows, selected):
    sketch = make(qtbot, vs(*rows), selected)
    assert _overlaps(sketch.label_rects()) == []


def test_labels_never_overlap_when_zoomed_far_out(qtbot):
    sketch = make(qtbot, vs("a = p_t6 - p_sb", "c = p_t5 - p_sb", "b = angle(a, c)"), "b")
    for _ in range(6):
        sketch.zoom_out()
    rects = sketch.label_rects()
    assert len(rects) >= 2 and _overlaps(rects) == []


# --- group variables --------------------------------------------------------------------------------------------


def test_group_mean_value_label(qtbot):
    sketch = make(qtbot, vs(THETA, THETA_MID), "theta_mid")
    value = [i for i in sketch.drawn_items() if i.role == "value"]
    assert [i.label for i in value] == ["mean of θ₄–θ₆"]


def test_group_sum_value_label(qtbot):
    sketch = make(qtbot, vs(PHI, PHI_TOT), "Phi_tot")
    assert [i.label for i in sketch.drawn_items() if i.role == "value"] == ["sum of φ₂–φ₉"]


def test_group_label_uses_the_family_name_as_written(qtbot):
    rows = ("bend[i] = angle(v_inv, p_t[i] - p_sb) for i = 1..9", "bend_mid = mean(bend[4..6])")
    sketch = make(qtbot, vs(*rows), "bend_mid")
    assert [i.label for i in sketch.drawn_items() if i.role == "value"] == ["mean of bend₄–bend₆"]


def test_group_label_is_written_on_the_sketch(qtbot):
    assert "mean of θ₄–θ₆" in make(qtbot, vs(THETA, THETA_MID), "theta_mid").label_texts()


def test_group_member_arcs_are_thin_components(qtbot):
    items = make(qtbot, vs(THETA, THETA_MID), "theta_mid").drawn_items()
    arcs = [i for i in items if i.kind == "angle"]
    assert [i.label for i in arcs] == ["theta_4", "theta_5", "theta_6"]
    assert {i.role for i in arcs} == {"component"}


def test_group_member_arcs_match_the_evaluation(qtbot):
    ev = evaluate(vs(THETA, THETA_MID), example_pose(), FPS, geometry_frames=(0,))
    items = make(qtbot, vs(THETA, THETA_MID), "theta_mid").drawn_items()
    for k in (4, 5, 6):
        want = next(g for g in ev.geometry[f"theta_{k}"] if g.kind == "angle")
        got = next(i for i in items if i.kind == "angle" and i.label == f"theta_{k}")
        assert np.allclose(got.xy, want.xy[0])


def test_group_highlights_the_tail_range(qtbot):
    items = make(qtbot, vs(THETA, THETA_MID), "theta_mid").drawn_items()
    rng = next(i for i in items if i.kind == "range")
    assert np.allclose(rng.xy, example_pose().xy[0][[T[4], T[5], T[6]]])


def test_group_value_text_is_the_evaluated_mean(qtbot):
    ev = evaluate(vs(THETA, THETA_MID), example_pose(), FPS, geometry_frames=(0,))
    sketch = make(qtbot, vs(THETA, THETA_MID), "theta_mid")
    assert sketch.value_text() == f"theta_mid = {ev.traces['theta_mid'][0]:.1f} deg"


def test_group_member_vectors_are_kept_for_each_member(qtbot):
    items = make(qtbot, vs(THETA, THETA_MID), "theta_mid").drawn_items()
    labels = {i.label for i in items if i.kind == "vector"}
    assert {"p_t4 - p_sb", "p_t5 - p_sb", "p_t6 - p_sb"} <= labels


def test_group_member_spin_is_disabled(qtbot):
    assert not make(qtbot, vs(THETA, THETA_MID), "theta_mid").member_spin.isEnabled()


def test_hover_on_the_group_element_names_the_group(qtbot):
    sketch = make(qtbot, vs(THETA, THETA_MID), "theta_mid")
    rng = next(i for i in sketch.drawn_items() if i.kind == "range")
    mx, my = sketch.to_screen(rng.xy).mean(axis=0)
    names = {sketch.hover_at(QPointF(mx + dx, my + dy)) for dx in range(-40, 41, 2) for dy in range(-40, 41, 2)}
    assert "mean of θ₄–θ₆" in names


# --- control labels ---------------------------------------------------------------------------------------------


def test_pose_box_has_a_visible_label(qtbot):
    sketch = make(qtbot)
    labels = {lbl.text(): lbl for lbl in sketch.findChildren(QLabel)}
    assert labels["Sketch pose:"].buddy() is sketch.pose_box


def test_member_spin_has_a_visible_label(qtbot):
    sketch = make(qtbot)
    labels = {lbl.text(): lbl for lbl in sketch.findChildren(QLabel)}
    assert labels["Member:"].buddy() is sketch.member_spin


# --- painting and speed -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("selected", [None, "theta", "theta_mid", "Phi_tot", "d"])
def test_painting_works_for_every_kind_of_selection(qtbot, selected):
    sketch = make(qtbot, vs(THETA, THETA_MID, PHI, PHI_TOT, LATERAL), selected)
    sketch.hover_at(sketch.key_rect("p_t1…p_t9").center())
    image = sketch.grab().toImage()
    assert not image.isNull()


def _long_file(tmp_path, n: int):
    base = np.array([[190, 100], [210, 100], [200, 120]] + [[200.0, 120 + 14 * k] for k in range(1, 10)], float)
    t = np.arange(n)
    xy = np.repeat(base[None], n, axis=0)
    xy[:, :, 0] += 10 * np.sin(t / 50.0)[:, None] * np.linspace(0, 1, 12)[None, :]
    track = PoseTrack(frames=t, xy=xy, likelihood=np.full((n, 12), 0.9))
    path = tmp_path / "long.h5"
    pose_table(track, "s").to_hdf(path, key="df_with_missing", format="table", mode="w")
    return path


def test_cursor_moves_with_labels_and_hover_stay_fast(qtbot, tmp_path):
    # the GUI-thread budget of the #16 review (100 ms per cursor move), now including label placement and a hover
    sketch = make(qtbot, vs(THETA, THETA_MID), "theta_mid")
    sketch.set_entries([PoseFileEntry(path=_long_file(tmp_path, 3000), source="external", fps=FPS, ticked=True)])
    sketch.pose_box.setCurrentIndex(1)
    sketch.label_rects()
    times = []
    for frame in (10, 11, 12, 300, 301, 2000, 2001, 2002):
        t0 = time.perf_counter()
        sketch.set_cursor_frame(frame)
        sketch.label_rects()
        sketch.hover_at(QPointF(200, 260))
        times.append(time.perf_counter() - t0)
    assert statistics.median(times) < 0.100, [round(t * 1000) for t in times]


def test_key_button_hides_the_key(qtbot):
    sketch = make(qtbot)
    sketch.key_button.setChecked(False)
    assert sketch.key_rect("p_sb").isEmpty()
    assert sketch.hover_at(QPointF(20, 120)) != "p_sb"
