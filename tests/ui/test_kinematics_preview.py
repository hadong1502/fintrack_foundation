"""Acceptance tests for ticket #21 (Kinematics: evaluation), part of #16: the background trace preview in the
Kinematics tab of a real main window (#16 user stories 60-65)."""

from __future__ import annotations

import threading

import numpy as np
from kinematics_pose_helpers import write_dlc

from fintrack.core import Project
from fintrack.ui.kinematics import TracePlot
from fintrack.ui.kinematics.preview import PREVIEW_DELAY_MS

WAIT = 5000
A = "a = angle(v_inv, p_t6 - p_sb)"
FAMILY = "theta[i] = angle(v_inv, p_t[i] - p_sb) for i = 1..9"


def _window(qtbot, tmp_path):
    from fintrack.ui import MainWindow

    window = MainWindow(Project.create(tmp_path / "p"))
    qtbot.addWidget(window)
    return window


def _tab_with_files(qtbot, tmp_path):
    tab = _window(qtbot, tmp_path).kinematics_tab
    tab.files_panel.ask_fps = lambda p: 100.0
    paths = [write_dlc(tmp_path / "fishA.h5"), write_dlc(tmp_path / "fishB.h5")]
    tab.files_panel.add_files(paths)
    for p in paths:
        tab.files_panel.set_ticked(p, True)
    return tab


def _with_row(qtbot, tmp_path, text=A):
    tab = _tab_with_files(qtbot, tmp_path)
    row = tab.table.add_row(text)
    tab.table.check_now()
    tab.table.select_row(row)
    return tab, row


def _wait_a(qtbot, tab, labels=("fishA: a", "fishB: a")):
    qtbot.waitUntil(lambda: tab.plot.curve_labels() == list(labels), timeout=WAIT)


def test_ticking_two_files_draws_two_traces(qtbot, tmp_path):
    # #16 user story 60: one trace per ticked file, updating as files are ticked
    tab, _ = _with_row(qtbot, tmp_path)
    _wait_a(qtbot, tab)
    tab.files_panel.set_ticked(tmp_path / "fishB.h5", False)
    qtbot.waitUntil(lambda: tab.plot.curve_labels() == ["fishA: a"], timeout=WAIT)


def test_selecting_family_draws_all_members(qtbot, tmp_path):
    # #16 user story 61: selecting a family shows every member (9 members x 2 files)
    tab, _ = _with_row(qtbot, tmp_path, FAMILY)
    qtbot.waitUntil(lambda: len(tab.plot.curve_labels()) == 18, timeout=WAIT)


def test_editing_a_formula_updates_the_trace(qtbot, tmp_path):
    # #16 user story 62: the preview follows the formula after typing pauses
    tab, row = _with_row(qtbot, tmp_path)
    _wait_a(qtbot, tab)
    y0 = tab.plot.curve_data("fishA: a")[1]
    tab.table.set_row_text(row, "a = 2 * angle(v_inv, p_t6 - p_sb)")
    tab.table.check_now()
    qtbot.waitUntil(lambda: np.allclose(tab.plot.curve_data("fishA: a")[1], 2 * y0, equal_nan=True), timeout=WAIT)


def test_cursor_and_ms_axis(qtbot, tmp_path):
    # #16 user story 63: ms axis from the file's fps (100 fps -> 10 ms per frame), movable cursor
    tab, _ = _with_row(qtbot, tmp_path)
    _wait_a(qtbot, tab)
    tab.plot.set_x_unit("ms")
    np.testing.assert_allclose(tab.plot.curve_data("fishA: a")[0], np.arange(5) * 10.0)
    with qtbot.waitSignal(tab.plot.cursorMoved) as sig:
        tab.plot.set_cursor_frame(3)
    assert sig.args == [3]


def test_unreadable_file_is_reported_and_others_still_plot(qtbot, tmp_path):
    # #16 user story 64: a file that cannot be read is named; the other files still plot
    tab, row = _with_row(qtbot, tmp_path)
    _wait_a(qtbot, tab)
    (tmp_path / "fishB.h5").write_bytes(b"not a pose file")
    tab.table.set_row_text(row, A.replace("p_t6", "p_t7"))
    tab.table.check_now()
    qtbot.waitUntil(lambda: "Couldn't read fishB" in tab.preview_message.text(), timeout=WAIT)
    assert tab.plot.curve_labels() == ["fishA: a"]


def test_evaluation_runs_off_the_ui_thread(qtbot, tmp_path, monkeypatch):
    # #16 user story 65 / spec: anything slow runs off the UI thread
    import fintrack.ui.kinematics.preview as pv

    threads = []
    real = pv.evaluate
    monkeypatch.setattr(pv, "evaluate", lambda *a, **k: (threads.append(threading.current_thread()), real(*a, **k))[1])
    tab, _ = _with_row(qtbot, tmp_path)
    _wait_a(qtbot, tab)
    assert threads and all(t is not threading.main_thread() for t in threads)


def test_newest_request_wins(qtbot, tmp_path):
    # #16 user story 62/65: typing quickly shows only the newest result
    tab, row = _with_row(qtbot, tmp_path)
    _wait_a(qtbot, tab)
    y0 = tab.plot.curve_data("fishA: a")[1]
    for k in range(1, 10):
        tab.table.set_row_text(row, f"a = {k} * angle(v_inv, p_t6 - p_sb)")
        tab.table.check_now()
    qtbot.waitUntil(lambda: np.allclose(tab.plot.curve_data("fishA: a")[1], 9 * y0, equal_nan=True), timeout=WAIT)
    qtbot.wait(2 * PREVIEW_DELAY_MS)
    assert np.allclose(tab.plot.curve_data("fishA: a")[1], 9 * y0, equal_nan=True)


def test_closing_window_during_evaluation(qtbot, tmp_path):
    # #16 user story 65: closing mid-evaluation must not crash or hang. Passes when no exception reaches
    # pytest-qt and the test returns.
    from fintrack.ui import MainWindow

    window = MainWindow(Project.create(tmp_path / "p"))
    window.show()  # not registered with qtbot: closing deletes the window (WA_DeleteOnClose)
    tab = window.kinematics_tab
    tab.files_panel.ask_fps = lambda p: 100.0
    paths = [write_dlc(tmp_path / "fishA.h5"), write_dlc(tmp_path / "fishB.h5")]
    tab.files_panel.add_files(paths)
    for p in paths:
        tab.files_panel.set_ticked(p, True)
    tab.table.add_row(A)
    tab.table.check_now()
    window.close()
    qtbot.wait(2 * PREVIEW_DELAY_MS + 500)


def test_tab_plot_is_trace_plot(qtbot, tmp_path):
    # #16 user story 60: the tab's plot is the trace plot
    assert isinstance(_window(qtbot, tmp_path).kinematics_tab.plot, TracePlot)
