"""Spec-review fix (#1, story 41): Auto-select runs over the ticked videos (the current video when none is ticked),
adding N frames per video to each video's own selection, with per-video progress in the status line."""

from __future__ import annotations

import numpy as np
import pytest
from synthetic import write_avi_frames

from fintrack.core import Project
from fintrack.ui import MainWindow

N = 5


def _video(path, n=120, shift=0):
    return write_avi_frames(path, [np.full((48, 64), (f * 7 + shift) % 256, np.uint8) for f in range(n)])


@pytest.fixture
def setup(qtbot, tmp_path):
    project = Project.create(tmp_path / "proj")
    a, b, c = project.add_videos(
        [_video(tmp_path / "fish_a.avi"), _video(tmp_path / "fish_b.avi", shift=50), _video(tmp_path / "fish_c.avi", shift=90)]
    )
    window = MainWindow(project)
    qtbot.addWidget(window)
    ws = window.finetune_workspace
    ws.videos.set_current(a)
    panel = ws.selection_panel
    panel.auto_box.setValue(N)
    return ws, panel, project, (a, b, c)


def _auto(project, vid):
    return [f for f, mark in project.frame_marks(vid).items() if mark == "auto"]


def test_two_ticked_videos_each_get_their_own_frames(setup):
    ws, panel, project, (a, b, c) = setup
    ws.videos.set_ticked([a, b])
    panel.auto_button.click()
    assert len(_auto(project, a)) == N and len(_auto(project, b)) == N
    assert project.frame_selection(c) == []


def test_without_ticks_only_the_current_video_is_used(setup):
    ws, panel, project, (a, b, c) = setup
    ws.videos.set_ticked([])
    panel.auto_button.click()
    assert len(_auto(project, a)) == N
    assert project.frame_selection(b) == [] and project.frame_selection(c) == []


def test_ticked_videos_other_than_the_current_one(setup):
    ws, panel, project, (a, b, c) = setup
    ws.videos.set_ticked([b, c])
    panel.auto_button.click()
    assert project.frame_selection(a) == []
    assert len(_auto(project, b)) == N and len(_auto(project, c)) == N


def test_the_frame_list_shows_the_current_videos_new_frames(setup):
    ws, panel, project, (a, b, _c) = setup
    ws.videos.set_ticked([a, b])
    panel.auto_button.click()
    assert panel.list.count() == N


def test_progress_names_each_video(setup):
    ws, panel, _project, (a, b, _c) = setup
    ws.videos.set_ticked([a, b])
    seen = []
    real = panel.status_label.setText
    panel.status_label.setText = lambda text: (seen.append(text), real(text))[1]
    panel.auto_button.click()
    assert any(a in t and "1/2" in t for t in seen) and any(b in t and "2/2" in t for t in seen)
    assert str(N) in seen[-1] and a in seen[-1] and b in seen[-1]


def test_a_missing_ticked_video_is_skipped_and_the_others_still_run(setup, tmp_path):
    ws, panel, project, (a, b, _c) = setup
    (tmp_path / "fish_b.avi").unlink()
    ws.videos.set_ticked([a, b])
    panel.auto_button.click()
    assert len(_auto(project, a)) == N and project.frame_selection(b) == []
    assert f"Skipped {b}" in panel.status_label.text()
