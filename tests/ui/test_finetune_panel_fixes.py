"""Fix-round tests for the Fine-tune panel (ticket #13 task 3): default names, label-window refresh, device probe."""

from __future__ import annotations

from finetune_fakes import labeled_project, make_library
from job_helpers import _register_model, fake_fine_tune

from fintrack.core import DeviceInfo, FineTuneSettings, JobRunner, JobStatus
from fintrack.ui import FineTunePanel
from fintrack.ui import finetune_panel as panel_module
from fintrack.ui.workspace import VideoWorkspace

WAIT = 60000
GPU = DeviceInfo("cuda:0", "Fake GPU")


def _setup(qtbot, tmp_path, counts=(12,), approve=True, device=GPU):
    project, _ids = labeled_project(tmp_path, counts, approve=approve)
    library = make_library(tmp_path, source_project=tmp_path / "missing_source")
    runner = JobRunner()
    workspace = VideoWorkspace(project, library=library, device=device, selection=True, runner=runner)
    qtbot.addWidget(workspace)
    panel = FineTunePanel(workspace, library, runner, device)
    qtbot.addWidget(panel)
    panel.job_fn = fake_fine_tune
    panel.confirm = lambda message: True
    return project, library, runner, workspace, panel


def test_default_name_is_free_after_a_success(qtbot, tmp_path):
    _project, _library, runner, _ws, panel = _setup(qtbot, tmp_path)
    try:
        first = panel.name_edit.text()
        with qtbot.waitSignal(panel.modelAdded, timeout=WAIT):
            panel.start_button.click()
        qtbot.waitUntil(lambda: panel.name_edit.text() == f"{first}-2", timeout=WAIT)
        assert panel.start_button.isEnabled()
    finally:
        runner.shutdown()


def test_default_name_skips_taken_names(qtbot, tmp_path):
    _project, library, runner, _ws, panel = _setup(qtbot, tmp_path)
    try:
        first = panel.name_edit.text()
        _register_model(str(library.root), FineTuneSettings(name=first))
        panel.refresh_models()
        assert panel.name_edit.text() == f"{first}-2"
    finally:
        runner.shutdown()


def test_typed_name_is_kept_on_refresh(qtbot, tmp_path):
    _project, _library, runner, _ws, panel = _setup(qtbot, tmp_path)
    try:
        panel.name_edit.setText("mine")
        panel.refresh_models()
        assert panel.name_edit.text() == "mine"
    finally:
        runner.shutdown()


def test_closing_the_review_grid_refreshes_the_summary(qtbot, tmp_path):
    _project, _library, runner, workspace, panel = _setup(qtbot, tmp_path, approve=False)
    try:
        assert "at least 6" in panel.summary_label.text()
        selection = workspace.selection_panel
        selection.refresh()
        selection.review_button.click()
        grid = selection.review_grid
        qtbot.addWidget(grid)
        for i in range(len(grid.tiles)):
            grid.set_current(i)
            grid.decide("approved")
        grid.close()
        qtbot.waitUntil(lambda: "12 approved" in panel.summary_label.text(), timeout=WAIT)
        assert panel.start_button.isEnabled()
    finally:
        runner.shutdown()


def test_device_none_uses_the_probed_device_for_the_cpu_confirm(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(panel_module, "select_device", lambda *a, **k: DeviceInfo("cpu", "Probed CPU"))
    _project, _library, runner, _ws, panel = _setup(qtbot, tmp_path, device=None)
    asked = []
    panel.confirm = lambda message: asked.append(message) or False
    try:
        assert "Probed CPU" in panel.summary_label.text()
        panel.start_button.click()
        assert runner.status is JobStatus.IDLE
        assert len(asked) == 1 and "CPU" in asked[0] and "about" in asked[0]
    finally:
        runner.shutdown()


def test_progress_bar_resets_on_a_new_run(qtbot, tmp_path):
    _project, _library, runner, _ws, panel = _setup(qtbot, tmp_path)
    try:
        panel.progress_bar.setValue(77)
        panel.start_button.click()
        assert panel.progress_bar.value() == 0
        qtbot.waitUntil(lambda: "px" in panel.result_label.text(), timeout=WAIT)
    finally:
        runner.shutdown()
