"""Final-review fix m6: the side panel scrolls so the Annotate tab fits a 768-px-high screen."""

from __future__ import annotations

from PySide6.QtWidgets import QScrollArea
from synthetic import write_avi
from test_filter_panel import _library

from fintrack.core import Project
from fintrack.ui.workspace import VideoWorkspace


def test_annotate_workspace_fits_a_small_screen(qtbot, tmp_path):
    project = Project.create(tmp_path / "proj")
    project.add_videos([write_avi(tmp_path / "v.avi", n=5)])
    ws = VideoWorkspace(project, library=_library(tmp_path), demo=True)
    qtbot.addWidget(ws)
    assert ws.minimumSizeHint().height() <= 600
    assert ws.findChildren(QScrollArea)
    assert ws.side_panel.indexOf(ws.filter_panel) >= 0  # the side_panel layout keeps its panels
