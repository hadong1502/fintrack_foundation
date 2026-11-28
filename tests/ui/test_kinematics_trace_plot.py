"""Acceptance tests for ticket #21 (Kinematics: evaluation), part of #16: the trace plot widget (#16 user stories 60-66).
Evaluations are built with the real `evaluate` on the literal tracks of tests/kinematics_eval_helpers.py."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fintrack.core.kinematics import PoseFileEntry, evaluate
from fintrack.ui.kinematics import TracePlot
from tests.kinematics_eval_helpers import FAMILY, bent_fish, ramp_track, rot_track, vs

A_ROW = "a = angle(v_inv, p_t6 - p_sb)"
eA = PoseFileEntry(Path("/x/fishA.h5"), "external", fps=100.0, ticked=True)
eB = PoseFileEntry(Path("/y/fishB_fintrack.h5"), "run", video_id="fishB", fps=50.0, ticked=True)


def _plot(qtbot) -> TracePlot:
    plot = TracePlot()
    qtbot.addWidget(plot)
    return plot


def _ev_ab():
    variables = vs(A_ROW, FAMILY)
    return evaluate(variables, bent_fish(30), 100.0), evaluate(variables, bent_fish(-30), 50.0)


def test_two_files_two_curves(qtbot):  # #16 user story 60
    plot = _plot(qtbot)
    evA, evB = _ev_ab()
    plot.show_variable([(eA, evA), (eB, evB)], "a")
    assert plot.curve_labels() == ["fishA: a", "fishB: a"]
    np.testing.assert_allclose(plot.curve_data("fishB: a")[1], evB.traces["a"])  # default rtol 1e-7
    assert plot.curve_color("fishA: a") != plot.curve_color("fishB: a") and plot.message_text() == ""


def test_family_draws_all_members_in_distinct_colours(qtbot):  # #16 user story 61
    plot = _plot(qtbot)
    evA, evB = _ev_ab()
    plot.show_variable([(eA, evA), (eB, evB)], "theta")
    assert plot.curve_labels() == [f"fishA: theta_{i}" for i in range(1, 10)] + [
        f"fishB: theta_{i}" for i in range(1, 10)
    ]
    assert len({plot.curve_color(f"fishA: theta_{i}") for i in range(1, 10)}) == 9
    assert plot.curve_color("fishA: theta_4") == plot.curve_color("fishB: theta_4")
    assert plot.curve_style("fishA: theta_4") == "solid" and plot.curve_style("fishB: theta_4") == "dash"


def test_x_axis_in_frames_and_ms(qtbot):  # #16 user story 62
    plot = _plot(qtbot)
    evA, evB = _ev_ab()
    plot.show_variable([(eA, evA), (eB, evB)], "a")
    assert plot.x_unit() == "frames" and plot.plot_widget.getAxis("bottom").labelText == "Frame"
    plot.set_x_unit("ms")
    np.testing.assert_allclose(plot.curve_data("fishB: a")[0], evB.frames * 1000 / 50.0)  # default rtol 1e-7
    assert plot.plot_widget.getAxis("bottom").labelText == "Time (ms)"
    with pytest.raises(ValueError):
        plot.set_x_unit("s")


def test_window_regions(qtbot):  # eA with window (1, 3), eB without; #16 user story 63
    plot = _plot(qtbot)
    evA, evB = _ev_ab()
    plot.show_variable([(replace(eA, window=(1, 3)), evA), (eB, evB)], "a")
    assert plot.window_regions() == [("fishA", 1.0, 3.0)]
    plot.set_x_unit("ms")
    assert plot.window_regions() == [("fishA", 10.0, 30.0)]


def test_angles_are_drawn_unwrapped(qtbot):  # rot_track([170, 175, 180, -175, -170]); #16 user story 64
    plot = _plot(qtbot)
    ev = evaluate(vs(A_ROW), rot_track([170, 175, 180, -175, -170]), 100.0)
    plot.show_variable([(eA, ev)], "a")
    np.testing.assert_allclose(plot.curve_data("fishA: a")[1], [170, 175, 180, 185, 190], atol=1e-9)


def test_summary_variable_shows_numbers_not_curves(qtbot):  # #16 user story 65
    plot = _plot(qtbot)
    variables = vs(FAMILY, "x = along(p_t6, v_inv)", "hi = tmax(x)", "pk[i] = tabsmax(theta[i]) for i = 1..2")
    track = ramp_track([0, 1, 2, 3, 4])
    ev = evaluate(variables, track, 100.0)
    ev_empty_window = evaluate(variables, track, 50.0, window=(100, 200))  # window beyond the track: summaries NaN
    plot.show_variable([(eA, ev), (eB, ev_empty_window)], "hi")
    assert plot.curve_labels() == []
    assert plot.summary_text().splitlines() == [f"fishA: hi = {ev.summaries['hi']:.4g} px", "fishB: hi = no data"]
    plot.show_variable([(eA, ev)], "pk")
    assert plot.summary_text().splitlines() == [
        f"fishA: pk_{i} = {ev.summaries[f'pk_{i}']:.4g} deg" for i in (1, 2)
    ]


def test_messages(qtbot):  # #16 user story 66
    plot = _plot(qtbot)
    ev = evaluate(vs("x = p_t6 + p_sb", "pt = mid(p_t1, p_t2)", A_ROW), bent_fish(30), 100.0)
    plot.show_variable([(eA, ev)], None)
    assert plot.message_text() == "Select a variable in the table to plot it."
    plot.show_variable([], "a")
    assert plot.message_text() == "Tick a pose file to plot it."
    plot.show_variable([(eA, ev)], "x")
    assert plot.message_text() == "Fix the errors in x to plot it."
    plot.show_variable([(eA, ev)], "pt")
    assert plot.message_text() == "pt is a point; only numbers, angles and summaries can be plotted."
    plot.show_variable([(eA, ev)], "v_ref")
    assert plot.message_text() == "v_ref is a vector; only numbers, angles and summaries can be plotted."
    assert plot.curve_labels() == []


def test_cursor_reports_frames(qtbot):  # #16 user story 62
    plot = _plot(qtbot)
    evA, _ = _ev_ab()
    plot.show_variable([(eA, evA)], "a")
    assert plot.cursor_frame() == 0
    with qtbot.waitSignal(plot.cursorMoved) as sig:
        plot.set_cursor_frame(3)
    assert sig.args == [3] and plot.cursor_frame() == 3
    plot.set_x_unit("ms")
    assert plot.cursor_line.value() == 30.0  # frame 3 at fps 100; exact
    with qtbot.waitSignal(plot.cursorMoved) as sig:
        plot.cursor_line.setValue(20.0)
    assert sig.args == [2]


def test_duplicate_file_labels_get_suffix(qtbot):  # #16 user story 60
    plot = _plot(qtbot)
    evA, _ = _ev_ab()
    e2 = replace(eA, path=Path("/z/fishA.h5"))
    plot.show_variable([(eA, evA), (e2, evA)], "a")
    assert plot.curve_labels() == ["fishA: a", "fishA (2): a"]
