"""Inner-loop tests: selecting a broken video never raises and cleans up."""

from __future__ import annotations

from synthetic import write_avi

from fintrack.core import Project
from fintrack.ui.workspace import VideoWorkspace


def _workspace(qtbot, tmp_path):
    project = Project.create(tmp_path / "proj")
    ids = project.add_videos([write_avi(tmp_path / "a.avi"), write_avi(tmp_path / "b.avi")])
    workspace = VideoWorkspace(project)
    qtbot.addWidget(workspace)
    return workspace, ids


def test_selecting_corrupt_video_shows_error_not_crash(qtbot, tmp_path):
    workspace, ids = _workspace(qtbot, tmp_path)
    workspace.videos.set_current(ids[1])
    (tmp_path / "a.avi").write_bytes(b"garbage")
    workspace.videos.set_current(ids[0])
    assert (workspace.current_source(), workspace.videos.warning_label.text() != "") == (None, True)


def test_changing_selection_closes_previous_source(qtbot, tmp_path):
    workspace, ids = _workspace(qtbot, tmp_path)
    workspace.videos.set_current(ids[0])
    first = workspace.current_source()
    workspace.videos.set_current(ids[1])
    assert (first._closed, workspace.current_source() is first) == (True, False)
