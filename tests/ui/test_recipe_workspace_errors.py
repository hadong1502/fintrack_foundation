"""Inner-loop tests: recipe errors surface as messages, never as exceptions out of Qt slots (ticket #4)."""

from __future__ import annotations

from synthetic import write_avi

from fintrack.core import Project
from fintrack.ui.workspace import VideoWorkspace


def _workspace(qtbot, tmp_path):
    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([write_avi(tmp_path / "a.avi")])
    ws = VideoWorkspace(project)
    qtbot.addWidget(ws)
    return project, vid, ws


def test_motion_view_on_missing_video_warns_and_turns_off(qtbot, tmp_path):
    project, vid, ws = _workspace(qtbot, tmp_path)
    ws.videos.set_current(vid)
    ws.shutdown()
    (tmp_path / "a.avi").unlink()
    ws.recipe_panel.motion_box.setChecked(True)  # background needs the video, which is gone
    assert not ws.recipe_panel.motion_box.isChecked()
    assert "not found" in ws.videos.warning_label.text().lower()
    assert not project.recipe(vid).motion_view


def test_crop_outside_frame_warns_without_raising(qtbot, tmp_path):
    _project, vid, ws = _workspace(qtbot, tmp_path)
    ws.videos.set_current(vid)
    ws.recipe_panel.crop_x.setValue(500)
    ws.recipe_panel.crop_box.setChecked(True)
    assert "crop" in ws.videos.warning_label.text()
