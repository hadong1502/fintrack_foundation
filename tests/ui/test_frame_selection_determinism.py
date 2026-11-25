"""Auto-select on the panel gives the same proposals for the same video (ticket #9)."""

from __future__ import annotations

from test_frame_selection_panel import _button, _setup


def _proposals(qtbot, tmp_path):
    project, vid, workspace = _setup(qtbot, tmp_path)
    _button(workspace, "Auto-select").click()
    return list(project.frame_selection(vid))


def test_two_clicks_on_the_same_video_give_the_same_proposals(qtbot, tmp_path):
    first = _proposals(qtbot, tmp_path / "one")
    second = _proposals(qtbot, tmp_path / "two")
    assert len(first) == 20
    assert first == second
