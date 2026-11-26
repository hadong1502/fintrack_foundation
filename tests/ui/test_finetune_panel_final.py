"""Final-review fixes for the Fine-tune panel (ticket #13): chart axis, name length, epoch wording."""

from __future__ import annotations

import pytest
from finetune_fakes import labeled_project, make_library
from job_helpers import _register_model
from job_helpers_final import fake_fine_tune_chart

from fintrack.core import DeviceInfo, FineTuneSettings, JobRunner, finetune
from fintrack.ui import FineTunePanel
from fintrack.ui.workspace import VideoWorkspace

WAIT = 60000
GPU = DeviceInfo("cuda:0", "Fake GPU")


def _setup(qtbot, tmp_path, job_fn=None):
    project, _ids = labeled_project(tmp_path, (12,))
    library = make_library(tmp_path, source_project=tmp_path / "missing_source")
    runner = JobRunner()
    workspace = VideoWorkspace(project, library=library, device=GPU, selection=True, runner=runner)
    qtbot.addWidget(workspace)
    panel = FineTunePanel(workspace, library, runner, GPU)
    qtbot.addWidget(panel)
    if job_fn is not None:
        panel.job_fn = job_fn
    panel.confirm = lambda message: True
    return library, runner, panel


def test_loss_chart_x_axis_ends_at_the_epoch_count(qtbot, tmp_path):
    _library, runner, panel = _setup(qtbot, tmp_path, fake_fine_tune_chart)
    try:
        panel.start_button.click()
        qtbot.waitUntil(lambda: "px" in panel.result_label.text(), timeout=WAIT)
        xs = [p.x() for p in panel.loss_chart.chart().series()[0].points()]
        assert xs == pytest.approx([0.0, 4.0, 8.0])  # standard + replay = 8 epochs; fractions 0.05 / 0.475 / 0.90
    finally:
        runner.shutdown()


def test_default_name_fits_the_name_rule_for_a_long_parent(qtbot, tmp_path):
    library, runner, panel = _setup(qtbot, tmp_path)
    try:
        long_name = "p" * 60
        _register_model(str(library.root), FineTuneSettings(name=long_name))
        panel.refresh_models()
        panel.parent_combo.setCurrentIndex(panel.parent_combo.findText(long_name))
        name = panel.name_edit.text()
        assert 0 < len(name) <= 64 - 3 and name.startswith("p") and "-ft-" in name
        assert panel.start_button.isEnabled(), panel.summary_label.text()
    finally:
        runner.shutdown()


def test_summary_says_1_epoch(qtbot, tmp_path, monkeypatch):
    monkeypatch.setitem(finetune.PRESET_EPOCHS["replay"], "quick", 1)
    _library, runner, panel = _setup(qtbot, tmp_path)
    try:
        panel.preset_combo.setCurrentIndex(panel.preset_combo.findData("quick"))
        text = panel.summary_label.text()
        assert "1 epoch ·" in text and "1 epochs" not in text
    finally:
        runner.shutdown()
