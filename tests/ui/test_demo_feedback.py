"""Final-review fix I-F1: Demo run feedback and queued clicks (ticket #7)."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication
from fakes import FakePredictor
from synthetic import write_avi

from fintrack.core import AnnotationSettings, FilterSettings, ModelLibrary, Project, write_model_package
from fintrack.ui.workspace import VideoWorkspace


def _library(tmp_path):
    lib = ModelLibrary(tmp_path / "lib")
    src = tmp_path / "src_m1"
    src.mkdir(parents=True, exist_ok=True)
    (src / "weights.bin").write_bytes(b"weights")
    (src / "config.txt").write_bytes(b"method: dummy\n")
    pkg = tmp_path / "pkgs" / "m1"
    pkg.parent.mkdir(parents=True, exist_ok=True)
    write_model_package(pkg, name="m1", weights=src / "weights.bin", config=src / "config.txt")
    lib.import_package(pkg)
    lib.set_default("m1")
    return lib


class _Spy(FakePredictor):
    def __init__(self, panel):
        super().__init__()
        self.panel = panel
        self.statuses: list[str] = []
        self.queue_click = False

    def predict(self, frames, **kwargs):
        self.statuses.append(self.panel.status_label.text())
        if self.queue_click:  # the user clicks Demo run again while the UI is frozen
            btn = self.panel.demo_button
            centre = QPointF(btn.rect().center())
            for kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease):
                down = kind == QEvent.Type.MouseButtonPress
                QApplication.postEvent(
                    btn,
                    QMouseEvent(
                        kind, centre, btn.mapToGlobal(centre), Qt.MouseButton.LeftButton,
                        Qt.MouseButton.LeftButton if down else Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                    ),
                )
        return super().predict(frames, **kwargs)


@pytest.fixture
def setup(qtbot, tmp_path):
    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([write_avi(tmp_path / "v.avi", n=80)])
    project.set_annotation_settings(AnnotationSettings(filters=FilterSettings(0.6, "flag", 50.0, 5)))
    ws = VideoWorkspace(project, library=_library(tmp_path), demo=True)
    qtbot.addWidget(ws)
    ws.show()
    spy = _Spy(ws.demo_panel)
    ws.demo_panel._factory = lambda info, device: spy
    ws.videos.set_current(vid)
    ws.demo_panel.run_demo()  # load the model once so the spy only sees the real run
    ws.demo_panel.clear()
    spy.statuses.clear()
    return ws, spy


def test_status_names_the_window_length_while_predicting(setup):
    ws, spy = setup
    ws.player.seek(40)
    ws.demo_panel.run_demo()
    assert "Running demo on 31 frames" in spy.statuses[-1]


def test_status_names_one_frame_without_speed_limit(setup):
    ws, spy = setup
    ws.filter_panel.speed_box.setChecked(False)
    ws.player.seek(40)
    ws.demo_panel.run_demo()
    assert "Running demo on 1 frame" in spy.statuses[-1]


def test_click_queued_during_predict_does_not_clear_overlay(setup):
    ws, spy = setup
    ws.player.seek(40)
    spy.queue_click = True
    ws.demo_panel.run_demo()
    for _ in range(5):
        QApplication.processEvents()
    assert ws.demo_panel.overlay.visible
