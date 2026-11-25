"""Acceptance tests for the frame view and player (ticket #3; #3 user story 17: default 30 fps, time in ms).

Synthetic videos: frame i is uniform grey 10*i, 20 frames of 64x48.
"""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from synthetic import write_avi, write_tif

from fintrack.core import VideoSource
from fintrack.ui.player import PlayerWidget


@pytest.fixture
def avi_source(tmp_path):
    with VideoSource(write_avi(tmp_path / "v.avi", n=20, size=(64, 48), fps=30.0)) as src:
        yield src


@pytest.fixture
def tif_source(tmp_path):
    with VideoSource(write_tif(tmp_path / "v.tif", n=20, size=(64, 48))) as src:
        yield src


def _make_player(qtbot, source):
    # Built inside each test (not a fixture) so a stub failure is reported as a test failure.
    widget = PlayerWidget()
    qtbot.addWidget(widget)
    widget.set_video(source)
    return widget


def test_set_video_shows_frame_zero(qtbot, avi_source):
    player = _make_player(qtbot, avi_source)
    assert (player.current_frame, player.frame_box.value()) == (0, 0)


def test_seek_updates_slider_box_and_signal(qtbot, avi_source):
    player = _make_player(qtbot, avi_source)
    with qtbot.waitSignal(player.frameChanged) as blocker:
        player.seek(7)
    assert blocker.args == [7]


def test_seek_moves_slider(qtbot, avi_source):
    player = _make_player(qtbot, avi_source)
    player.seek(7)
    assert player.scrub_slider.value() == 7


def test_seek_clamps_to_range_high(qtbot, avi_source):
    player = _make_player(qtbot, avi_source)
    player.seek(99)
    assert player.current_frame == 19


def test_seek_clamps_to_range_low(qtbot, avi_source):
    player = _make_player(qtbot, avi_source)
    player.seek(10)
    player.seek(-5)
    assert player.current_frame == 0


def test_frame_box_entry_seeks(qtbot, avi_source):
    player = _make_player(qtbot, avi_source)
    player.frame_box.setValue(12)
    assert player.current_frame == 12


def _focused(player, qtbot):
    player.show()
    qtbot.waitExposed(player)
    player.setFocus()


def test_right_key_steps_one(qtbot, avi_source):
    player = _make_player(qtbot, avi_source)
    _focused(player, qtbot)
    qtbot.keyClick(player, Qt.Key_Right)
    assert player.current_frame == 1


def test_shift_right_key_steps_ten(qtbot, avi_source):
    player = _make_player(qtbot, avi_source)
    _focused(player, qtbot)
    qtbot.keyClick(player, Qt.Key_Right)
    qtbot.keyClick(player, Qt.Key_Right, Qt.ShiftModifier)
    assert player.current_frame == 11


def test_default_playback_fps_is_30(qtbot, avi_source):
    player = _make_player(qtbot, avi_source)
    # #3 user story 17
    assert player.playback_fps == 30.0


def test_play_advances_and_stops_at_end(qtbot, avi_source):
    player = _make_player(qtbot, avi_source)
    player.set_playback_fps(1000)
    player.play()
    qtbot.waitUntil(lambda: not player.playing, timeout=3000)
    assert player.current_frame == 19


def test_time_label_in_ms(qtbot, avi_source):
    player = _make_player(qtbot, avi_source)
    # frame 3 at 30 fps = 100.0 ms (#3 user story 17: time in ms)
    player.seek(3)
    assert player.time_label.text() == "100.0 ms"


def test_tif_without_fps_shows_fps_unknown(qtbot, tif_source):
    widget = PlayerWidget()
    qtbot.addWidget(widget)
    widget.set_video(tif_source)
    assert widget.time_label.text() == "fps unknown"


def test_frame_transform_applied_to_display(qtbot, tif_source):
    # uint8 tif frames are exact (frame 2 is 20), so no decode-rounding tolerance is needed: 255 - 20 = 235.
    widget = PlayerWidget()
    qtbot.addWidget(widget)
    widget.set_video(tif_source)
    widget.set_frame_transform(lambda f, i: 255 - f)
    widget.seek(2)
    assert widget.view.frame_item.pixmap().toImage().pixelColor(32, 24).red() == 235


def test_no_video_disables_controls(qtbot):
    widget = PlayerWidget()
    qtbot.addWidget(widget)
    widget.set_video(None)
    controls = [widget.play_button, widget.scrub_slider, widget.frame_box, widget.speed_box]
    assert not any(c.isEnabled() for c in controls)
