"""Fixes after the UX-round review (#16): Save plot errors, wrapping of every region, include caption, sketch handler
guards, reference axis clipping, flush of pending edits on close."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QAbstractScrollArea, QCheckBox, QLabel, QScrollArea

from fintrack.core import Project
from fintrack.core.kinematics import PoseFileEntry, evaluate
from fintrack.ui.kinematics import KinematicsTab, TracePlot
from tests.kinematics_eval_helpers import FAMILY, bent_fish, vs

eA = PoseFileEntry(Path("/x/fishA.h5"), "external", fps=100.0, ticked=True)


def _plot(qtbot) -> TracePlot:
    plot = TracePlot()
    qtbot.addWidget(plot)
    plot.resize(900, 500)
    plot.show()
    ev = evaluate(vs("a = angle(v_inv, p_t6 - p_sb)", FAMILY), bent_fish(30), 100.0)
    plot.show_variable([(eA, ev)], "theta")
    return plot


def _tab(qtbot, tmp_path) -> KinematicsTab:
    tab = KinematicsTab(Project.create(tmp_path / "p"))
    qtbot.addWidget(tab)
    return tab


# ---- 1. Save plot errors
@pytest.mark.parametrize("ext", [".png", ".svg", ".pdf"])
def test_save_plot_to_unwritable_place_shows_error_and_returns_none(qtbot, tmp_path, ext):
    plot = _plot(qtbot)
    plot.choose_plot_file = lambda s: str(tmp_path / "no_such_folder" / f"t{ext}")
    shown = []
    plot.show_save_message = lambda text, ok: shown.append((text, ok))
    assert plot.save_plot() is None  # nothing escapes
    assert len(shown) == 1 and shown[0][1] is False and shown[0][0]
    assert not (tmp_path / "no_such_folder").exists()


def test_save_plot_button_with_bad_path_does_not_raise_and_labels_the_error(qtbot, tmp_path):
    plot = _plot(qtbot)
    plot.choose_plot_file = lambda s: str(tmp_path / "nope" / "t.svg")
    plot.save_button.click()
    assert "nope" in plot.save_label.text() or "Couldn't" in plot.save_label.text()


def test_save_plot_success_says_where(qtbot, tmp_path):
    plot = _plot(qtbot)
    target = tmp_path / "t.png"
    plot.choose_plot_file = lambda s: str(target)
    shown = []
    plot.show_save_message = lambda text, ok: shown.append((text, ok))
    assert plot.save_plot() == str(target)
    assert shown and shown[0][1] is True and str(target) in shown[0][0]


def test_save_plot_leaves_nothing_connected_to_the_view_box(qtbot, tmp_path, monkeypatch):
    import pyqtgraph as pg

    calls = []

    class Spy(pg.LegendItem):
        def _GraphicsWidgetAnchor__geometryChanged(self, *a):  # the slot pyqtgraph connects to the parent
            calls.append(1)
            super()._GraphicsWidgetAnchor__geometryChanged(*a)

    monkeypatch.setattr(pg, "LegendItem", Spy)
    plot = _plot(qtbot)
    vb = plot.plot_widget.getPlotItem().vb
    plot.choose_plot_file = lambda s: str(tmp_path / "t.svg")
    plot.save_plot()
    calls.clear()
    vb.geometryChanged.emit()
    assert calls == []


# ---- 2. wrapping
def _hscroll_visible(tab) -> list[str]:
    bad = []
    for area in tab.findChildren(QAbstractScrollArea):
        bar = area.horizontalScrollBar()
        if isinstance(area, QScrollArea) and bar.isVisible() and bar.maximum() > 0:
            bad.append(type(area.widget()).__name__)
    return bad


def test_default_size_tab_needs_no_horizontal_scrollbar(qtbot, tmp_path):
    tab = _tab(qtbot, tmp_path)
    tab.resize(1100, 750)
    tab.show()
    qtbot.wait(100)
    assert _hscroll_visible(tab) == []


def _rows(widgets) -> int:
    top = widgets[0].window()
    return len({w.mapTo(top, w.rect().topLeft()).y() // 10 for w in widgets})


def test_table_buttons_wrap_when_narrow(qtbot, tmp_path):
    from fintrack.ui.kinematics import VariableTable

    t = VariableTable(Project.create(tmp_path / "p"))
    qtbot.addWidget(t)
    buttons = [t.add_button, t.delete_button, t.up_button, t.down_button, t.save_button, t.load_button,
               t.library_button, t.help_button]
    t.resize(900, 400)
    t.show()
    qtbot.wait(50)
    wide = _rows(buttons)
    t.resize(200, 400)
    qtbot.wait(50)
    assert wide == 1 and _rows(buttons) > wide


def test_plot_toolbar_wraps_when_narrow(qtbot):
    plot = _plot(qtbot)
    controls = [plot.unit_box, plot.palette_box, plot.background_box, plot.save_button]
    plot.resize(1000, 400)
    qtbot.wait(50)
    wide = _rows(controls)
    plot.resize(250, 400)
    qtbot.wait(50)
    assert wide == 1 and _rows(controls) > wide


# ---- 3. include tick caption
def test_include_tick_has_visible_caption(qtbot, tmp_path):
    tab = _tab(qtbot, tmp_path)
    panel = tab.files_panel
    panel._entries = [PoseFileEntry(Path("/x/fishA.h5"), "external", fps=100.0, ticked=True)]
    panel._rebuild()
    ticks = [c for c in panel.findChildren(QCheckBox) if c.toolTip() == "Include this file"]
    assert len(ticks) == 1
    tick = ticks[0]
    captioned = tick.text() or any(
        l.buddy() is tick for l in panel.findChildren(QLabel)
    )
    assert captioned


# ---- 5. sketch handlers never raise
def test_sketch_mouse_and_wheel_handlers_swallow_errors(qtbot, monkeypatch):
    from fintrack.ui.kinematics import FishSketch
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtCore import QPoint

    sk = FishSketch()
    qtbot.addWidget(sk)
    sk.resize(300, 300)
    sk.show()

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(sk, "hover_at", boom)
    monkeypatch.setattr(sk, "_zoom_about", boom)
    move = QMouseEvent(QEvent.MouseMove, QPointF(10, 10), QPointF(10, 10), Qt.NoButton, Qt.NoButton, Qt.NoModifier)
    sk.mouseMoveEvent(move)
    wheel = QWheelEvent(QPointF(10, 10), QPointF(10, 10), QPoint(0, 0), QPoint(0, 120), Qt.NoButton, Qt.NoModifier,
                        Qt.NoScrollPhase, False)
    sk.wheelEvent(wheel)


# ---- 6. reference axis clipped to the drawing area
def test_reference_axis_is_clipped_to_the_drawing_area(qtbot):
    from fintrack.ui.kinematics import FishSketch

    sk = FishSketch()
    qtbot.addWidget(sk)
    sk.resize(300, 300)
    sk.show()
    area = sk.drawing_rect()
    assert area.top() >= sk._bar.geometry().bottom()
    assert area.bottom() <= sk.height() and area.width() == sk.width()


# ---- 7. flush on close
def test_pending_name_edit_is_saved_when_the_tab_closes(qtbot, tmp_path):
    project = Project.create(tmp_path / "p")
    tab = KinematicsTab(project)
    qtbot.addWidget(tab)
    row = tab.table.add_row("x = 1")
    tab.table.check_now()
    tab.table.row_count()
    tab.table.set_row_label(row, "My name")  # saved only after the delay
    tab.close()
    saved = project.kinematics_state().variable_set.definitions
    assert saved[row].label == "My name"
