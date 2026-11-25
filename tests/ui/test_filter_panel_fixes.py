"""Final-review fixes N5, m1, m3 for the filter panel (ticket #7)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from fintrack.core import DEMO_WINDOW, Project
from fintrack.ui import FilterPanel


def _panel(qtbot, tmp_path):
    project = Project.create(tmp_path / "proj")
    panel = FilterPanel(project)
    qtbot.addWidget(panel)
    return project, panel


def test_typing_a_cutoff_saves_at_most_once(qtbot, tmp_path):
    project, panel = _panel(qtbot, tmp_path)
    saves = []
    original = project.set_annotation_settings
    project.set_annotation_settings = lambda s: (saves.append(s), original(s))[1]
    panel.show()
    panel.cutoff_spin.setFocus()
    panel.cutoff_spin.selectAll()
    QTest.keyClicks(panel.cutoff_spin, "0.75")
    QTest.keyClick(panel.cutoff_spin, Qt.Key.Key_Return)
    assert panel.cutoff_spin.value() == 0.75
    assert len(saves) <= 1


def test_spins_do_not_track_keyboard(qtbot, tmp_path):
    _, panel = _panel(qtbot, tmp_path)
    assert not any(s.keyboardTracking() for s in (panel.cutoff_spin, panel.speed_spin, panel.gap_spin))


def test_gap_maximum_is_the_demo_window(qtbot, tmp_path):
    _, panel = _panel(qtbot, tmp_path)
    assert panel.gap_spin.maximum() == DEMO_WINDOW == 15


def test_gap_spin_disabled_without_speed_limit(qtbot, tmp_path):
    _, panel = _panel(qtbot, tmp_path)
    assert not panel.gap_spin.isEnabled()
    panel.speed_box.setChecked(True)
    assert panel.gap_spin.isEnabled()
    panel.speed_box.setChecked(False)
    assert not panel.gap_spin.isEnabled()
    assert panel.settings().filters.max_gap == panel.gap_spin.value()  # the value is still saved
