"""Spec-review fix M5 (#1): when the project file cannot be written, a UI action that saves shows the error in the
main window's status bar instead of raising out of a Qt slot (pytest-qt fails a test on an exception in a slot)."""

from __future__ import annotations

import pytest
from synthetic import write_avi

from fintrack.core import ModelLibrary, Project
from fintrack.core import project as project_module
from fintrack.ui import MainWindow

MESSAGE = "Cannot save project file"


@pytest.fixture
def setup(qtbot, tmp_path):
    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([write_avi(tmp_path / "a.avi", n=20)])
    window = MainWindow(project, library=ModelLibrary(tmp_path / "lib"))
    qtbot.addWidget(window)
    for ws in (window.annotate_workspace, window.finetune_workspace):
        ws.videos.set_current(vid)
    return window, project, vid


@pytest.fixture
def locked(monkeypatch):
    """Every later project save fails as if another program kept the file open."""

    def denied(source, target):
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(project_module, "_replace_with_retry", denied)


def _message(window) -> str:
    return window.statusBar().currentMessage()


def test_recipe_slider_change_shows_a_save_error(setup, locked):
    window, _project, _vid = setup
    window.annotate_workspace.recipe_panel.brightness_slider.setValue(40)
    assert MESSAGE in _message(window)


def test_apply_to_ticked_videos_shows_a_save_error(setup, locked):
    window, _project, vid = setup
    ws = window.annotate_workspace
    ws.videos.set_ticked([vid])
    ws.recipe_panel.apply_ticked_button.click()
    assert MESSAGE in _message(window)


def test_add_frame_shows_a_save_error(setup, locked):
    window, _project, _vid = setup
    window.finetune_workspace.selection_panel.add_button.click()
    assert MESSAGE in _message(window)


def test_remove_frames_shows_a_save_error(setup, monkeypatch):
    window, project, vid = setup
    panel = window.finetune_workspace.selection_panel
    project.add_frames(vid, [2, 4])
    panel.refresh()
    panel.list.selectAll()
    monkeypatch.setattr(project_module, "_replace_with_retry", _deny)
    panel.remove_button.click()
    assert MESSAGE in _message(window)


def _deny(source, target):
    raise PermissionError(5, "Access is denied")


def test_filter_setting_change_shows_a_save_error(setup, locked):
    window, _project, _vid = setup
    box = window.annotate_workspace.filter_panel.tail_chain_box
    box.setChecked(not box.isChecked())
    assert MESSAGE in _message(window)


def test_run_option_change_shows_a_save_error(setup, locked):
    window, _project, _vid = setup
    box = window.annotate_workspace.run_panel.labeled_video_box
    box.setChecked(not box.isChecked())
    assert MESSAGE in _message(window)


def test_removing_a_video_shows_a_save_error(setup, locked):
    window, _project, vid = setup
    window.annotate_workspace.videos.remove([vid])
    assert MESSAGE in _message(window)
