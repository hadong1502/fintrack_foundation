"""UX round (#16, package P4): palette, side legend, Save plot, background, labelled controls of the trace plot."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QComboBox, QLabel, QSplitter

from fintrack.core.kinematics import PoseFileEntry, evaluate
from fintrack.ui.kinematics import TracePlot
from tests.kinematics_eval_helpers import FAMILY, bent_fish, vs

eA = PoseFileEntry(Path("/x/fishA.h5"), "external", fps=100.0, ticked=True)
eB = PoseFileEntry(Path("/y/fishB.h5"), "external", fps=50.0, ticked=True)


def _plot(qtbot, files=(eA,), name="theta") -> TracePlot:
    plot = TracePlot()
    qtbot.addWidget(plot)
    plot.resize(900, 500)
    plot.show()
    ev = evaluate(vs("a = angle(v_inv, p_t6 - p_sb)", FAMILY), bent_fish(30), 100.0)
    plot.show_variable([(e, ev) for e in files], name)
    return plot


def _fam(plot, f="fishA"):
    return [plot.curve_color(f"{f}: theta_{i}") for i in range(1, 10)]


def test_palette_choices_and_default(qtbot):
    plot = _plot(qtbot)
    assert plot.palette_names() == ["viridis", "plasma", "cividis", "coolwarm", "distinct"]
    assert plot.palette() == "viridis"
    assert [plot.palette_box.itemText(i) for i in range(plot.palette_box.count())] == ["viridis", "plasma", "cividis", "coolwarm", "distinct"]


@pytest.mark.parametrize("name", ["viridis", "plasma", "cividis", "coolwarm", "distinct"])
def test_every_palette_gives_nine_distinct_family_colours(qtbot, name):
    plot = _plot(qtbot)
    plot.set_palette(name)
    assert len(set(_fam(plot))) == 9


def test_palette_changes_colours_and_box_follows(qtbot):
    plot = _plot(qtbot)
    before = _fam(plot)
    plot.palette_box.setCurrentText("plasma")
    assert plot.palette() == "plasma" and _fam(plot) != before
    assert len(plot.curve_labels()) == 9  # redrawn, not duplicated


def test_gradient_is_ordered_for_viridis(qtbot):
    plot = _plot(qtbot)
    lum = [0.299 * QColor(c).red() + 0.587 * QColor(c).green() + 0.114 * QColor(c).blue() for c in _fam(plot)]  # luma: viridis is monotone in it
    assert lum == sorted(lum) or lum == sorted(lum, reverse=True)


def test_unknown_palette_rejected(qtbot):
    with pytest.raises(ValueError):
        _plot(qtbot).set_palette("nope")


def test_files_keep_line_styles_and_member_colours(qtbot):
    plot = _plot(qtbot, files=(eA, eB))
    assert plot.curve_style("fishA: theta_4") == "solid" and plot.curve_style("fishB: theta_4") == "dash"
    assert plot.curve_color("fishA: theta_4") == plot.curve_color("fishB: theta_4")


def test_legend_is_in_resizable_side_splitter(qtbot):
    plot = _plot(qtbot)
    assert isinstance(plot.splitter, QSplitter)
    assert plot.splitter.indexOf(plot.plot_widget) >= 0 and plot.splitter.indexOf(plot.legend_panel) >= 0
    assert plot.plot_widget.getPlotItem().legend is None
    assert plot.legend_entries() == plot.curve_labels()
    plot.splitter.setSizes([600, 100])
    plot.splitter.setSizes([400, 300])
    assert plot.legend_panel.width() > 100


def test_legend_updates_and_scrolls(qtbot):
    plot = _plot(qtbot, files=(eA, eB))
    assert len(plot.legend_entries()) == 18
    plot.show_variable([], "theta")
    assert plot.legend_entries() == []
    from PySide6.QtWidgets import QAbstractScrollArea
    assert plot.legend_panel.findChildren(QAbstractScrollArea)


@pytest.mark.parametrize("ext,magic", [(".png", b"\x89PNG"), (".svg", b"<?xml"), (".pdf", b"%PDF")])
def test_save_plot_writes_file(qtbot, tmp_path, ext, magic):
    plot = _plot(qtbot)
    target = tmp_path / f"trace{ext}"
    asked = []
    plot.choose_plot_file = lambda suggested: (asked.append(suggested), str(target))[1]
    plot.save_button.click()
    assert asked and target.stat().st_size > 100
    assert target.read_bytes()[:8].lstrip().startswith(magic)


def test_save_plot_cancel_writes_nothing(qtbot, tmp_path):
    plot = _plot(qtbot)
    plot.choose_plot_file = lambda s: None
    assert plot.save_plot() is None
    assert list(tmp_path.iterdir()) == []


def test_save_plot_without_extension_is_png(qtbot, tmp_path):
    plot = _plot(qtbot)
    plot.choose_plot_file = lambda s: str(tmp_path / "noext")
    out = plot.save_plot()
    assert Path(out).suffix == ".png" and Path(out).stat().st_size > 100


def test_background_default_white_and_black_adapts(qtbot):
    plot = _plot(qtbot)
    assert plot.background() == "White"
    assert [plot.background_box.itemText(i) for i in range(plot.background_box.count())] == ["White", "Black"]
    assert QColor(plot.plot_widget.backgroundBrush().color()).name() == "#ffffff"
    assert QColor(plot.foreground_color()).lightness() < 100
    plot.background_box.setCurrentText("Black")
    assert plot.background() == "Black"
    assert QColor(plot.plot_widget.backgroundBrush().color()).name() == "#000000"
    assert QColor(plot.foreground_color()).lightness() > 155
    assert QColor(plot.cursor_line.pen.color()).name() == QColor(plot.foreground_color()).name()
    assert plot.plot_widget.getAxis("bottom").pen().color().name() == QColor(plot.foreground_color()).name()


def test_background_survives_redraw_and_unknown_rejected(qtbot):
    plot = _plot(qtbot)
    plot.set_background("Black")
    plot.set_x_unit("ms")
    assert plot.background() == "Black"
    with pytest.raises(ValueError):
        plot.set_background("Pink")


def test_every_control_has_visible_label(qtbot):
    plot = _plot(qtbot)
    texts = {l.text() for l in plot.findChildren(QLabel)}
    assert {"X axis:", "Palette:", "Background:"} <= texts
    for box in plot.findChildren(QComboBox):
        assert any(l.buddy() is box for l in plot.findChildren(QLabel)), box
    assert plot.save_button.text() == "Save plot…"


def test_saved_svg_contains_every_legend_label_and_screen_has_no_extra_legend(qtbot, tmp_path):
    plot = _plot(qtbot, files=(eA, eB))
    target = tmp_path / "t.svg"
    plot.choose_plot_file = lambda s: str(target)
    scene_items_before = len(plot.plot_widget.scene().items())
    plot.save_plot()
    text = target.read_text(encoding="utf-8")
    for label in plot.curve_labels():
        assert label in text, label
    assert len(plot.plot_widget.scene().items()) == scene_items_before  # legend removed again
    assert plot.legend_entries() == plot.curve_labels()


@pytest.mark.parametrize("ext", [".png", ".pdf"])
def test_other_formats_still_written_with_legend(qtbot, tmp_path, ext):
    plot = _plot(qtbot)
    plot.choose_plot_file = lambda s: str(tmp_path / f"t{ext}")
    assert Path(plot.save_plot()).stat().st_size > 100
