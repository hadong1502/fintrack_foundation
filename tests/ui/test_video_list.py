"""Acceptance tests for the video list and workspace (ticket #3; #3 user story 4: videos by path, missing ones relocatable).

Synthetic videos: 20 frames of 64x48 at 30 fps.
"""

from __future__ import annotations

import os

from synthetic import write_avi

from fintrack.core import Project
from fintrack.ui import MainWindow
from fintrack.ui.video_list import VideoListWidget
from fintrack.ui.workspace import VideoWorkspace

COL_VIDEO, COL_FRAMES, COL_FPS, COL_SIZE, COL_STATUS = range(5)


def _project_with_videos(tmp_path, names=("a", "b")):
    project = Project.create(tmp_path / "proj")
    paths = [write_avi(tmp_path / f"{n}.avi") for n in names]
    ids = project.add_videos(paths)
    return project, paths, ids


def _make_list(qtbot, project):
    # Built inside each test (not a fixture) so a stub failure is reported as a test failure.
    widget = VideoListWidget(project)
    qtbot.addWidget(widget)
    return widget


def _make_workspace(qtbot, project):
    widget = VideoWorkspace(project)
    qtbot.addWidget(widget)
    return widget


def _project_with_missing_video(tmp_path):
    project, paths, ids = _project_with_videos(tmp_path)
    moved = tmp_path / "moved.avi"
    os.replace(paths[0], moved)
    reopened = Project.open(project.folder)
    return reopened, ids, moved


def test_lists_project_videos_with_metadata(qtbot, tmp_path):
    project, _, _ = _project_with_videos(tmp_path)
    widget = _make_list(qtbot, project)
    row = widget.tree.topLevelItem(0)
    assert (widget.tree.topLevelItemCount(), row.text(COL_FRAMES), row.text(COL_SIZE)) == (2, "20", "64\u00d748")


def test_add_paths_adds_rows(qtbot, tmp_path):
    project, _, _ = _project_with_videos(tmp_path, names=("a",))
    widget = _make_list(qtbot, project)
    widget.add_paths([write_avi(tmp_path / "c.avi")])
    assert widget.tree.topLevelItemCount() == 2


def test_add_unsupported_path_shows_warning(qtbot, tmp_path):
    project, _, _ = _project_with_videos(tmp_path)
    widget = _make_list(qtbot, project)
    widget.show()
    qtbot.waitExposed(widget)
    txt = tmp_path / "notes.txt"
    txt.write_text("not a video")
    widget.add_paths([txt])
    assert widget.warning_label.isVisible()


def test_add_unsupported_path_leaves_rows_unchanged(qtbot, tmp_path):
    project, _, _ = _project_with_videos(tmp_path)
    widget = _make_list(qtbot, project)
    widget.show()
    qtbot.waitExposed(widget)
    txt = tmp_path / "notes.txt"
    txt.write_text("not a video")
    widget.add_paths([txt])
    assert widget.tree.topLevelItemCount() == 2


def test_tick_all_and_ticked_ids(qtbot, tmp_path):
    project, _, ids = _project_with_videos(tmp_path)
    widget = _make_list(qtbot, project)
    widget.tick_all()
    assert sorted(widget.ticked_ids()) == sorted(ids)


def test_tick_all_emits_ticked_changed(qtbot, tmp_path):
    project, _, ids = _project_with_videos(tmp_path)
    widget = _make_list(qtbot, project)
    with qtbot.waitSignal(widget.tickedChanged) as blocker:
        widget.tick_all()
    assert sorted(blocker.args[0]) == sorted(ids)


def test_missing_video_marked_and_warned(qtbot, tmp_path):
    project, _, _ = _project_with_missing_video(tmp_path)
    widget = _make_list(qtbot, project)
    assert widget.tree.topLevelItem(0).text(COL_STATUS) == "missing"


def test_missing_video_warning_names_the_video(qtbot, tmp_path):
    project, ids, _ = _project_with_missing_video(tmp_path)
    widget = _make_list(qtbot, project)
    assert ids[0] in widget.warning_label.text()


def test_relocate_clears_missing(qtbot, tmp_path):
    project, ids, moved = _project_with_missing_video(tmp_path)
    widget = _make_list(qtbot, project)
    widget.relocate(ids[0], moved)
    assert widget.tree.topLevelItem(0).text(COL_STATUS) == ""


def test_selecting_video_loads_player(qtbot, tmp_path):
    project, _, ids = _project_with_videos(tmp_path)
    workspace = _make_workspace(qtbot, project)
    workspace.videos.set_current(ids[1])
    assert (workspace.player.current_frame, workspace.current_source().n_frames) == (0, 20)


def test_selecting_missing_video_shows_message_not_crash(qtbot, tmp_path):
    project, ids, _ = _project_with_missing_video(tmp_path)
    workspace = _make_workspace(qtbot, project)
    workspace.videos.set_current(ids[0])
    assert workspace.current_source() is None


def test_main_window_with_project_has_workspaces(qtbot, tmp_path):
    project, _, _ = _project_with_videos(tmp_path)
    window = MainWindow(project)
    qtbot.addWidget(window)
    titles = [window.tabs.tabText(i) for i in range(window.tabs.count())]
    assert (isinstance(window.annotate_workspace, VideoWorkspace), titles) == (
        True,
        ["Annotate", "Fine-tune", "Models", "Settings", "Kinematics"],
    )
