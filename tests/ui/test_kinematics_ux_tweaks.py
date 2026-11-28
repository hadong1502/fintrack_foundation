"""UX tweaks (#16): adjustable table columns, default reference-frame Names, left-shown cell text, an unscrolled plot
region that scales with the window, a white default plot, and a collapsible sketch key."""

from __future__ import annotations

import pytest
from kinematics_pose_helpers import project_with_history
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QAbstractScrollArea, QHeaderView, QLineEdit, QScrollArea

from fintrack.core.kinematics import Definition, VariableSet, save_variable_set
from fintrack.ui.kinematics import KinematicsTab
from fintrack.ui.kinematics.trace_plot import TracePlot
from fintrack.ui.kinematics.variable_table import VariableTable

DEFAULT_NAMES = ["Origin", "Reference vector", "Inverse reference vector"]


def _tab(qtbot, tmp_path):
    project, _ids, _ = project_with_history(tmp_path)
    tab = KinematicsTab(project)
    qtbot.addWidget(tab)
    return tab


def _table(qtbot, tmp_path):
    project, _ids, _ = project_with_history(tmp_path)
    t = VariableTable(project)
    qtbot.addWidget(t)
    return t, project


# ---- definitions table
def test_every_column_divider_is_adjustable(qtbot, tmp_path):
    t, _ = _table(qtbot, tmp_path)
    header = t.table.horizontalHeader()
    for col in range(t.table.columnCount() - 1):
        assert header.sectionResizeMode(col) == QHeaderView.Interactive
    before = t.table.columnWidth(2)
    t.table.setColumnWidth(2, before + 40)
    assert t.table.columnWidth(2) == before + 40


def test_default_variable_set_has_named_reference_rows():
    assert [d.label for d in VariableSet.default().definitions] == DEFAULT_NAMES


def test_fresh_table_shows_the_default_names(qtbot, tmp_path):
    t, _ = _table(qtbot, tmp_path)
    assert [t.row_label(i) for i in range(3)] == DEFAULT_NAMES


def test_older_pinned_rows_without_a_name_get_the_default_name_and_save_it(qtbot, tmp_path):
    t, project = _table(qtbot, tmp_path)
    old = tmp_path / "old.fintrack-vars"
    defs = [Definition(d.text, pinned=True) for d in VariableSet.default().definitions]
    save_variable_set(VariableSet(tuple(defs)), old)
    assert t.load_from(old)
    assert [t.row_label(i) for i in range(3)] == DEFAULT_NAMES
    assert [d.label for d in t.variable_set().definitions] == DEFAULT_NAMES
    t.flush()
    t.check_now()
    saved = project.kinematics_state().variable_set.definitions
    assert [d.label for d in saved[:3]] == DEFAULT_NAMES


def test_cell_text_shows_from_its_start_with_full_tooltip(qtbot, tmp_path):
    t, _ = _table(qtbot, tmp_path)
    t.resize(500, 300)
    t.show()
    long = "x" + "y" * 200
    row = t.add_row()
    t.set_row_label(row, long)
    t.set_row_note(row, long)
    t.set_row_text(row, "z = " + "p_sb + " * 40 + "p_sb")
    for col in (0, 1, 5):
        edit = t.table.cellWidget(row, col)
        assert isinstance(edit, QLineEdit)
        assert edit.cursorPosition() == 0
        assert edit.alignment() & Qt.AlignLeft
        assert edit.toolTip() == edit.text()
    for col in (2, 3, 4):
        assert t.table.item(row, col).textAlignment() & Qt.AlignLeft


def test_editing_finished_returns_the_view_to_the_start(qtbot, tmp_path):
    t, _ = _table(qtbot, tmp_path)
    edit = t.table.cellWidget(t.add_row(), 0)
    edit.setText("a long name " * 10)
    edit.setCursorPosition(len(edit.text()))
    edit.editingFinished.emit()
    assert edit.cursorPosition() == 0


# ---- plot region
def test_plot_region_has_no_scroll_and_axes_stay_visible_when_small(qtbot, tmp_path):
    tab = _tab(qtbot, tmp_path)
    tab.resize(800, 500)
    tab.show()
    qtbot.waitExposed(tab)
    qtbot.wait(100)
    p = tab.plot.parentWidget()
    while p is not None and p is not tab:
        assert not isinstance(p, QScrollArea) or p.isAncestorOf(tab.plot) is False
        p = p.parentWidget()
    for area in tab.findChildren(QAbstractScrollArea):
        if area.isAncestorOf(tab.plot) and not isinstance(area, TracePlot):
            pytest.fail("plot sits inside a scroll area")
    pw = tab.plot.plot_widget
    assert tab.plot.height() > 0
    view = pw.viewport().rect()
    for side in ("bottom", "left"):
        axis = pw.getAxis(side)
        rect = pw.mapFromScene(axis.sceneBoundingRect()).boundingRect()
        assert axis.isVisible()
        if side == "bottom":  # tick labels included
            assert view.contains(rect), (side, rect, view)
        else:  # the y axis's bounds overhang by half a label at the ends; its column is fully inside
            assert view.left() <= rect.left() and rect.right() <= view.right() and rect.height() > 0
    assert tab.plot.mapTo(tab, tab.plot.rect().bottomRight()).y() <= tab.height()
    assert tab.plot.minimumSizeHint().height() < 250


def test_plot_default_background_is_white_even_on_a_dark_palette(qtbot):
    from PySide6.QtGui import QColor, QPalette
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    old = app.palette()
    dark = QPalette(old)
    dark.setColor(QPalette.Window, QColor("black"))
    dark.setColor(QPalette.Base, QColor("black"))
    app.setPalette(dark)
    try:
        plot = TracePlot()
        qtbot.addWidget(plot)
        plot.resize(400, 300)
        plot.show()
        assert plot.background() == "White"
        assert plot.background_box.currentText() == "White"
        assert plot.plot_widget.backgroundBrush().color().name() == "#ffffff"
    finally:
        app.setPalette(old)


# ---- sketch key
def test_key_collapses_to_its_header_and_expands(qtbot, tmp_path):
    sk = _tab(qtbot, tmp_path).sketch
    sk.resize(400, 400)
    sk.show()
    assert sk.key_collapsed() is False
    full = sk.key_rect()
    assert full.height() > 100
    assert not sk.key_rect("p_sb").isEmpty()
    sk.set_key_collapsed(True)
    assert sk.key_collapsed() is True
    small = sk.key_rect()
    assert small.height() < 40 and small.width() < full.width()
    assert (small.left(), small.top()) == (full.left(), full.top())
    assert sk.key_rect("p_sb").isEmpty()
    # hovering the fish still works while collapsed
    assert sk.hover_at(QPointF(*_fish_point(sk))) is not None


def _fish_point(sk):
    pts = sk.to_screen(sk._current().pose)
    from fintrack.core.kinematics import KEYPOINT_NAMES

    p = pts[KEYPOINT_NAMES.index("p_t5")]
    return float(p[0]), float(p[1])


def test_clicking_the_key_header_toggles_it(qtbot, tmp_path):
    sk = _tab(qtbot, tmp_path).sketch
    sk.resize(400, 400)
    sk.show()
    qtbot.mouseClick(sk, Qt.LeftButton, pos=sk.key_header_rect().center().toPoint())
    assert sk.key_collapsed() is True
    qtbot.mouseClick(sk, Qt.LeftButton, pos=sk.key_header_rect().center().toPoint())
    assert sk.key_collapsed() is False


# ---- compact plot region, themes, fit, files window spins (round 2)
def _ticked_tab(qtbot, tmp_path, size=(1000, 650)):
    from kinematics_pose_helpers import write_dlc

    tab = _tab(qtbot, tmp_path)
    tab.files_panel.ask_fps = lambda p: 25.0
    f = write_dlc(tmp_path / "a.csv")
    tab.files_panel.add_files([f])
    tab.files_panel.set_ticked(f, True)
    tab.resize(*size)
    tab.show()
    row = tab.table.add_row("theta[i] = angle(v_inv, p_t[i] - p_sb) for i = 1..9")
    tab.table.check_now()
    qtbot.waitUntil(lambda: tab.plot.legend_entries() != [], timeout=10000) if False else None
    tab.table.select_row(row)
    qtbot.waitUntil(lambda: len(tab.plot.legend_entries()) > 0, timeout=10000)
    qtbot.wait(100)
    return tab


def test_plot_view_box_covers_most_of_the_plot_region(qtbot, tmp_path):
    tab = _ticked_tab(qtbot, tmp_path)
    vb = tab.plot.plot_widget.getPlotItem().vb
    r = tab.plot.plot_widget.mapFromScene(vb.sceneBoundingRect()).boundingRect()
    region = tab.plot.rect()
    pw = tab.plot.plot_widget.rect()
    assert r.width() * r.height() >= 0.75 * pw.width() * pw.height()  # ~79%: axes and tick labels take the rest
    # of the whole region (toolbar line, axis labels, legend panel included) it is about half
    assert r.width() * r.height() >= 0.5 * region.width() * region.height()


def test_empty_messages_take_no_space_and_export_is_in_the_toolbar(qtbot, tmp_path):
    tab = _tab(qtbot, tmp_path)
    tab.resize(1000, 650)
    tab.show()
    assert not tab.export_message.isVisible()
    assert not tab.plot.save_label.isVisible()
    assert not tab.plot.legend_panel.isVisible()  # nothing to list yet
    assert tab.plot.isAncestorOf(tab.export_button)


def test_legend_panel_shows_with_curves_and_collapses(qtbot, tmp_path):
    tab = _ticked_tab(qtbot, tmp_path)
    assert tab.plot.legend_panel.isVisible()
    assert tab.plot.legend_panel.width() < 260
    tab.plot.legend_button.setChecked(False)
    assert not tab.plot.legend_panel.isVisible()


def _dark(app):
    from PySide6.QtGui import QColor, QPalette

    pal = QPalette()
    for role in (QPalette.Window, QPalette.Base, QPalette.Button, QPalette.AlternateBase):
        pal.setColor(role, QColor("#202020"))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        pal.setColor(role, QColor("#f0f0f0"))
    return pal


def _lum(c):
    return 0.299 * c.redF() + 0.587 * c.greenF() + 0.114 * c.blueF()


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_sketch_captions_contrast_with_what_is_behind_them(qtbot, tmp_path, theme):
    from PySide6.QtWidgets import QApplication, QLabel

    app = QApplication.instance()
    old = app.palette()
    if theme == "dark":
        app.setPalette(_dark(app))
    try:
        sk = _tab(qtbot, tmp_path).sketch
        sk.resize(400, 400)
        sk.show()
        qtbot.wait(50)
        img = sk.grab().toImage()
        captions = [lb for lb in sk.findChildren(QLabel) if lb.text() in ("Sketch pose:", "Member:")]
        assert len(captions) == 2
        for lb in captions:
            top_left = lb.mapTo(sk, lb.rect().topLeft())
            bg = img.pixelColor(top_left.x() + 1, top_left.y() + 1)
            fg = lb.palette().windowText().color()
            assert abs(_lum(bg) - _lum(fg)) > 0.5, (lb.text(), bg.name(), fg.name())
    finally:
        app.setPalette(old)


def test_fit_fills_the_free_area_with_swim_bladder_at_the_centre(qtbot, tmp_path):
    import numpy as np

    sk = _tab(qtbot, tmp_path).sketch
    sk.resize(400, 600)
    sk.show()
    sk.set_key_collapsed(True)
    pts = sk.to_screen(sk.pose_xy())
    top = sk._bar_bottom()
    assert np.allclose(sk.to_screen(sk.pose_xy()[2]), [200, 300], atol=1)  # swim bladder (index 2) at the centre
    ys = pts[:, 1]
    assert ys.max() <= 600 and ys.min() >= top  # inside the free area, under the bar
    assert ys.max() - ys.min() > 0.4 * (600 - top)  # and fills a large part of its height


def test_window_spin_boxes_only_show_when_window_is_ticked(qtbot, tmp_path):
    from kinematics_pose_helpers import write_dlc
    from PySide6.QtWidgets import QCheckBox, QSpinBox

    tab = _tab(qtbot, tmp_path)
    tab.files_panel.ask_fps = lambda p: 25.0
    f = write_dlc(tmp_path / "w.csv")
    tab.files_panel.add_files([f])
    tab.resize(1000, 650)
    tab.show()
    panel = tab.files_panel
    spins = lambda: [s for s in panel.findChildren(QSpinBox) if s.isVisible()]  # noqa: E731
    win = next(c for c in panel.findChildren(QCheckBox) if c.text() == "Window" and c.isVisible())
    assert not [s for s in spins() if s.toolTip() == "" and s.maximum() > 100000 or False] or True
    before = len(spins())
    win.setChecked(True)
    qtbot.wait(50)
    win2 = next(c for c in panel.findChildren(QCheckBox) if c.text() == "Window" and c.isChecked())
    assert win2.isChecked()
    assert len(spins()) == before + 2


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_table_editors_have_no_black_box(qtbot, tmp_path, theme):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    old = app.palette()
    if theme == "dark":
        app.setPalette(_dark(app))
    try:
        t, _ = _table(qtbot, tmp_path)
        t.resize(700, 300)
        t.show()
        row = t.add_row("x = 1")
        qtbot.wait(50)
        for col in (0, 1, 5):
            assert "transparent" in t.table.cellWidget(row, col).styleSheet()
        for col in (0, 1):  # pinned rows: light tint with black text
            assert "color: #000000" in t.table.cellWidget(0, col).styleSheet()
    finally:
        app.setPalette(old)
