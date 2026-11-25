"""Inner-loop tests: selecting a broken video never raises and cleans up."""

from __future__ import annotations

from synthetic import write_avi

from fintrack.core import Project, VideoError
from fintrack.ui import MainWindow
from fintrack.ui.workspace import VideoWorkspace


def _is_closed(source) -> bool:
    try:
        source.frame(0)
    except VideoError:
        return True
    return False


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
    assert (_is_closed(first), workspace.current_source() is first) == (True, False)


def _window(qtbot, tmp_path):
    project = Project.create(tmp_path / "proj")
    project.add_videos([write_avi(tmp_path / "a.avi")])
    window = MainWindow(project)
    qtbot.addWidget(window)
    return window, project


def test_add_in_one_tab_shows_in_other_tab(qtbot, tmp_path):
    window, _ = _window(qtbot, tmp_path)
    window.annotate_workspace.videos.add_paths([write_avi(tmp_path / "c.avi")])
    assert window.finetune_workspace.videos.tree.topLevelItemCount() == 2


def test_remove_in_one_tab_clears_other_tab(qtbot, tmp_path):
    window, _ = _window(qtbot, tmp_path)
    fine = window.finetune_workspace
    fine.videos.set_current("a")
    assert fine.current_source() is not None
    window.annotate_workspace.videos.remove(["a"])
    assert (fine.videos.tree.topLevelItemCount(), fine.current_source()) == (0, None)


def test_selecting_unknown_id_does_not_raise(qtbot, tmp_path):
    workspace, _ = _workspace(qtbot, tmp_path)
    workspace._on_video_selected("nope")
    assert workspace.current_source() is None


def test_closing_window_releases_sources(qtbot, tmp_path):
    window, _ = _window(qtbot, tmp_path)
    workspace = window.annotate_workspace
    workspace.videos.set_current("a")
    source = workspace.current_source()
    window.close()
    assert _is_closed(source)
