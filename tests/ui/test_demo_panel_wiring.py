"""Regression tests for the demo panel's state in the real selection path (ticket #6 task 4, fix round 1).

The panel is built before a video is selected (as MainWindow does), unlike test_demo_panel.py.
"""

from __future__ import annotations

from synthetic import write_avi
from fakes import FakePredictor

from fintrack.core import ModelLibrary, Project, write_model_package
from fintrack.ui import DemoPanel, MainWindow
from fintrack.ui.workspace import VideoWorkspace


def _library(tmp_path, *names):
    lib = ModelLibrary(tmp_path / "lib")
    for name in names:
        src = tmp_path / f"src_{name}"
        src.mkdir(parents=True, exist_ok=True)
        (src / "weights.bin").write_bytes(b"weights")
        (src / "config.txt").write_bytes(b"method: dummy\n")
        pkg = tmp_path / "pkgs" / name
        pkg.parent.mkdir(parents=True, exist_ok=True)
        write_model_package(pkg, name=name, weights=src / "weights.bin", config=src / "config.txt")
        lib.import_package(pkg)
    if names:
        lib.set_default(names[0])
    return lib


def _project(tmp_path, n=2):
    project = Project.create(tmp_path / "proj")
    ids = project.add_videos([write_avi(tmp_path / f"v{i}.avi") for i in range(n)])
    return project, ids


def test_button_enabled_after_selecting_video_with_workspace_built_panel(qtbot, tmp_path):
    project, ids = _project(tmp_path)
    workspace = VideoWorkspace(project, library=_library(tmp_path, "m1"), demo=True)
    qtbot.addWidget(workspace)
    workspace.videos.set_current(ids[1])
    assert workspace.demo_panel.demo_button.isEnabled()


def test_main_window_button_enabled_and_overlay_cleared_when_switching_videos(qtbot, tmp_path):
    project, ids = _project(tmp_path)
    window = MainWindow(project, library=_library(tmp_path, "m1"))
    qtbot.addWidget(window)
    workspace = window.annotate_workspace
    panel = workspace.demo_panel
    panel._factory = lambda i, d: FakePredictor()
    for vid in (ids[0], ids[1], ids[0]):
        workspace.videos.set_current(vid)
        assert panel.demo_button.isEnabled()
        panel.demo_button.click()
        assert panel.overlay.visible
        workspace.videos.set_current(ids[1] if vid == ids[0] else ids[0])
        assert not panel.overlay.visible
        assert panel.demo_button.isEnabled()


def test_missing_video_disables_button_and_says_so(qtbot, tmp_path):
    project, ids = _project(tmp_path, n=1)
    (tmp_path / "v0.avi").unlink()
    workspace = VideoWorkspace(project)
    qtbot.addWidget(workspace)
    panel = DemoPanel(workspace, _library(tmp_path, "m1"), predictor_factory=lambda i, d: FakePredictor())
    qtbot.addWidget(panel)
    workspace.videos.set_current(ids[0])
    assert not panel.demo_button.isEnabled()
    assert "missing" in panel.status_label.text().lower()


def test_model_change_clears_overlay(qtbot, tmp_path):
    project, ids = _project(tmp_path, n=1)
    workspace = VideoWorkspace(project)
    qtbot.addWidget(workspace)
    panel = DemoPanel(workspace, _library(tmp_path, "m1", "m2"), predictor_factory=lambda i, d: FakePredictor())
    qtbot.addWidget(panel)
    workspace.videos.set_current(ids[0])
    panel.demo_button.click()
    assert panel.overlay.visible
    panel.model_box.setCurrentIndex(1)
    assert not panel.overlay.visible


def test_refresh_models_clears_overlay(qtbot, tmp_path):
    project, ids = _project(tmp_path, n=1)
    workspace = VideoWorkspace(project)
    qtbot.addWidget(workspace)
    panel = DemoPanel(workspace, _library(tmp_path, "m1", "m2"), predictor_factory=lambda i, d: FakePredictor())
    qtbot.addWidget(panel)
    workspace.videos.set_current(ids[0])
    panel.demo_button.click()
    panel.refresh_models()
    assert not panel.overlay.visible


def test_button_disabled_while_model_loads(qtbot, tmp_path):
    project, ids = _project(tmp_path, n=1)
    workspace = VideoWorkspace(project)
    qtbot.addWidget(workspace)
    seen = []

    def factory(info, device):
        seen.append(panel.demo_button.isEnabled())
        return FakePredictor()

    panel = DemoPanel(workspace, _library(tmp_path, "m1"), predictor_factory=factory)
    qtbot.addWidget(panel)
    workspace.videos.set_current(ids[0])
    panel.demo_button.click()
    assert seen == [False]
    assert panel.demo_button.isEnabled()


def test_shutdown_releases_cached_predictors(qtbot, tmp_path):
    project, ids = _project(tmp_path, n=1)
    workspace = VideoWorkspace(project, library=_library(tmp_path, "m1"), demo=True)
    qtbot.addWidget(workspace)
    panel = workspace.demo_panel
    panel._factory = lambda i, d: FakePredictor()
    workspace.videos.set_current(ids[0])
    panel.demo_button.click()
    assert panel._predictors
    workspace.shutdown()
    assert not panel._predictors


def test_status_not_stuck_on_loading_after_bail_out(qtbot, tmp_path):
    project, ids = _project(tmp_path, n=1)
    workspace = VideoWorkspace(project, library=_library(tmp_path, "m1", "m2"), demo=True)
    qtbot.addWidget(workspace)
    panel = workspace.demo_panel
    workspace.videos.set_current(ids[0])

    def factory(info, device):
        panel.model_box.setCurrentIndex(1)  # the model changes during the load
        return FakePredictor()

    panel._factory = factory
    panel.demo_button.click()
    assert "Loading" not in panel.status_label.text()
