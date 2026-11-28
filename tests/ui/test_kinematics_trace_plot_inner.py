"""Inner-loop tests for the trace plot (ticket #21 task 4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg

from fintrack.core.kinematics import PoseFileEntry, evaluate
from fintrack.ui.kinematics import TracePlot
from tests.kinematics_eval_helpers import FAMILY, bent_fish, ramp_track, vs

eA = PoseFileEntry(Path("/x/fishA.h5"), "external", fps=100.0, ticked=True)
eB = PoseFileEntry(Path("/y/fishB.h5"), "external", fps=50.0, ticked=True)


def _plot(qtbot) -> TracePlot:
    plot = TracePlot()
    qtbot.addWidget(plot)
    return plot


def _ev(*rows, fps=100.0, track=None):
    return evaluate(vs(*rows), track if track is not None else bent_fish(30), fps)


def test_set_cursor_frame_same_frame_emits_nothing(qtbot):
    plot = _plot(qtbot)
    plot.show_variable([(eA, _ev("a = angle(v_inv, p_t6 - p_sb)"))], "a")
    with qtbot.assertNotEmitted(plot.cursorMoved):
        plot.set_cursor_frame(0)


def test_cursor_outside_frames_moves_to_first_frame(qtbot):
    plot = _plot(qtbot)
    ev = _ev("a = angle(v_inv, p_t6 - p_sb)")
    plot.show_variable([(eA, ev)], "a")
    plot.set_cursor_frame(4)
    plot.show_variable([(eA, evaluate(vs("a = angle(v_inv, p_t6 - p_sb)"), ramp_track([0, 1]), 100.0))], "a")
    assert plot.cursor_frame() == 0


def test_ms_cursor_uses_first_file_fps(qtbot):
    plot = _plot(qtbot)
    ev = _ev("a = angle(v_inv, p_t6 - p_sb)")
    plot.show_variable([(eB, ev), (eA, ev)], "a")  # first file fps 50 -> 20 ms per frame
    plot.set_x_unit("ms")
    plot.set_cursor_frame(2)
    assert plot.cursor_line.value() == 40.0
    with qtbot.waitSignal(plot.cursorMoved) as sig:
        plot.cursor_line.setValue(60.0)
    assert sig.args == [3]


def test_unit_box_switches_unit(qtbot):
    plot = _plot(qtbot)
    plot.unit_box.setCurrentText("ms")
    assert plot.x_unit() == "ms"
    plot.unit_box.setCurrentText("Frames")
    assert plot.x_unit() == "frames"


def test_curves_are_downsampled_and_clipped_and_gap_on_nan(qtbot):
    plot = _plot(qtbot)
    plot.show_variable([(eA, _ev("a = angle(v_inv, p_t6 - p_sb)"))], "a")
    item = next(i for i in plot.plot_widget.getPlotItem().listDataItems())
    assert isinstance(item, pg.PlotDataItem)
    assert item.opts["autoDownsample"] and item.opts["downsampleMethod"] == "peak"
    assert item.opts["clipToView"] and item.opts["connect"] == "finite"


def test_palette_has_at_least_nine_distinct_colours(qtbot):
    plot = _plot(qtbot)
    plot.show_variable([(eA, _ev(FAMILY))], "theta")
    cols = {plot.curve_color(f"fishA: theta_{i}") for i in range(1, 10)}
    assert len(cols) == 9 and all(c.startswith("#") and len(c) == 7 for c in cols)


def test_dimensionless_summary_has_no_unit_suffix(qtbot):
    plot = _plot(qtbot)
    ev = _ev("x = along(p_t6, v_inv)", "n = tmax(x) / tmax(x)", track=ramp_track([1, 2, 3]))
    plot.show_variable([(eA, ev)], "n")
    assert plot.summary_text() == f"fishA: n = {ev.summaries['n']:.4g}"
