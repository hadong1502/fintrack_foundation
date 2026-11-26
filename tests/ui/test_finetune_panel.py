"""Fine-tune panel on the Fine-tune tab (ticket #13 task 3).

Spec: #13, user stories 55-63. Jobs run in a spawned process (job_helpers fakes stand in for run_fine_tune), so
every test that starts one shuts the runner down in `finally`. `job_fn` and `confirm` mirror RunPanel's seams.
"""

from __future__ import annotations

from finetune_fakes import labeled_project, make_library
from job_helpers import boom_any, fake_fine_tune, fake_fine_tune_losses, fake_fine_tune_wait, slow_count
from PySide6.QtCore import Qt

from fintrack.core import DeviceInfo, JobRunner, JobStatus
from fintrack.ui import FineTunePanel, MainWindow
from fintrack.ui.workspace import VideoWorkspace

WAIT = 60000  # ms; a spawned job process needs a few seconds to import
GPU = DeviceInfo("cuda:0", "Fake GPU")


def _setup(qtbot, tmp_path, counts=(12,), device=GPU, job_fn=fake_fine_tune):
    project, _ids = labeled_project(tmp_path, counts)
    library = make_library(tmp_path, source_project=tmp_path / "missing_source")
    runner = JobRunner()
    workspace = VideoWorkspace(project, library=library, device=device, selection=True, runner=runner)
    qtbot.addWidget(workspace)
    panel = FineTunePanel(workspace, library, runner, device)
    qtbot.addWidget(panel)
    panel.job_fn = job_fn
    panel.confirm = lambda message: True
    return library, runner, panel


def _index(combo, data):
    return next(i for i in range(combo.count()) if combo.itemData(i) == data)


def test_lists_parents_and_defaults(qtbot, tmp_path):
    library, runner, panel = _setup(qtbot, tmp_path)
    try:
        names = [panel.parent_combo.itemText(i) for i in range(panel.parent_combo.count())]
        assert names == [m.name for m in library.list()]
        assert panel.parent_combo.currentText() == library.default().name
    finally:
        runner.shutdown()


def test_default_preset_is_standard(qtbot, tmp_path):
    _library, runner, panel = _setup(qtbot, tmp_path)
    try:
        assert panel.preset_combo.currentText() == "Standard"
    finally:
        runner.shutdown()


def test_default_training_data_is_replay(qtbot, tmp_path):
    _library, runner, panel = _setup(qtbot, tmp_path)
    try:
        assert panel.data_combo.currentData() == "replay"
    finally:
        runner.shutdown()


def test_data_options_in_order(qtbot, tmp_path):
    _library, runner, panel = _setup(qtbot, tmp_path)
    try:
        assert [panel.data_combo.itemData(i) for i in range(panel.data_combo.count())] == ["replay", "full", "none"]
    finally:
        runner.shutdown()


def test_full_option_disabled_with_reason(qtbot, tmp_path):
    _library, runner, panel = _setup(qtbot, tmp_path)
    try:
        i = _index(panel.data_combo, "full")
        assert not panel.data_combo.model().item(i).isEnabled()
        assert "not found" in panel.data_combo.itemData(i, Qt.ItemDataRole.ToolTipRole)
    finally:
        runner.shutdown()


def test_summary_shows_counts_and_estimate(qtbot, tmp_path):
    _library, runner, panel = _setup(qtbot, tmp_path, counts=(12,))
    try:
        text = panel.summary_label.text()
        assert all(part in text for part in ("12 approved", "5 held out", "8 epochs", "about"))
    finally:
        runner.shutdown()


def test_start_enabled_with_enough_labels(qtbot, tmp_path):
    _library, runner, panel = _setup(qtbot, tmp_path, counts=(12,))
    try:
        assert panel.start_button.isEnabled()
    finally:
        runner.shutdown()


def test_start_disabled_with_reason(qtbot, tmp_path):
    _library, runner, panel = _setup(qtbot, tmp_path, counts=(3,))
    try:
        assert not panel.start_button.isEnabled()
        assert "at least 6" in panel.summary_label.text()
    finally:
        runner.shutdown()


def test_default_name_starts_with_parent_ft(qtbot, tmp_path):
    _library, runner, panel = _setup(qtbot, tmp_path)
    try:
        assert panel.name_edit.text().startswith(f"{panel.parent_combo.currentText()}-ft-")
    finally:
        runner.shutdown()


def test_cpu_confirm_declined_submits_nothing(qtbot, tmp_path):
    _library, runner, panel = _setup(qtbot, tmp_path, device=DeviceInfo("cpu", "CPU"))
    asked = []
    panel.confirm = lambda message: asked.append(message) or False
    try:
        panel.start_button.click()
        assert runner.status is JobStatus.IDLE
        assert len(asked) == 1 and "CPU" in asked[0] and "about" in asked[0]
    finally:
        runner.shutdown()


def test_start_submits_and_reports_result(qtbot, tmp_path):
    _library, runner, panel = _setup(qtbot, tmp_path)
    try:
        with qtbot.waitSignal(panel.jobStarted, timeout=WAIT):
            panel.start_button.click()
        qtbot.waitUntil(lambda: "px" in panel.result_label.text(), timeout=WAIT)
        text = panel.result_label.text()
        assert "held-out" in text and "1.23 px" in text and "2.50 px" in text
    finally:
        runner.shutdown()


def test_result_text_names_new_model_and_parent(qtbot, tmp_path):
    _library, runner, panel = _setup(qtbot, tmp_path)
    try:
        name = panel.name_edit.text()
        panel.start_button.click()
        qtbot.waitUntil(lambda: "px" in panel.result_label.text(), timeout=WAIT)
        assert panel.result_label.text() == (
            f"New model {name}: 1.23 px on 5 held-out frames (parent base: 2.50 px)"
        )
    finally:
        runner.shutdown()


def test_model_added_emitted_with_new_model(qtbot, tmp_path):
    library, runner, panel = _setup(qtbot, tmp_path)
    try:
        name = panel.name_edit.text()
        with qtbot.waitSignal(panel.modelAdded, timeout=WAIT) as blocker:
            panel.start_button.click()
        assert blocker.args[0].name == name
        assert name in [m.name for m in library.list()]
    finally:
        runner.shutdown()


def test_start_disables_start_and_enables_cancel(qtbot, tmp_path):
    _library, runner, panel = _setup(qtbot, tmp_path, job_fn=fake_fine_tune_wait)
    try:
        panel.start_button.click()
        assert not panel.start_button.isEnabled() and panel.cancel_button.isEnabled()
    finally:
        runner.shutdown()


def test_cancel_reports_no_model(qtbot, tmp_path):
    library, runner, panel = _setup(qtbot, tmp_path, job_fn=fake_fine_tune_wait)
    before = [m.name for m in library.list()]
    try:
        panel.start_button.click()
        qtbot.waitUntil(lambda: runner.status is JobStatus.RUNNING, timeout=WAIT)
        panel.cancel_button.click()
        qtbot.waitUntil(lambda: "No model was added" in panel.result_label.text(), timeout=WAIT)
        assert panel.result_label.text() == "Fine-tune cancelled. No model was added."
        assert [m.name for m in library.list()] == before
    finally:
        runner.shutdown()


def test_failure_message(qtbot, tmp_path):
    _library, runner, panel = _setup(qtbot, tmp_path, job_fn=boom_any)
    try:
        panel.start_button.click()
        qtbot.waitUntil(lambda: panel.result_label.text() != "", timeout=WAIT)
        assert panel.result_label.text().startswith("Fine-tune failed")
    finally:
        runner.shutdown()


def test_loss_chart_plots_progress(qtbot, tmp_path):
    _library, runner, panel = _setup(qtbot, tmp_path, job_fn=fake_fine_tune_losses)
    try:
        panel.start_button.click()
        qtbot.waitUntil(lambda: "px" in panel.result_label.text(), timeout=WAIT)
        series = panel.loss_chart.chart().series()
        assert len(series) == 1 and series[0].count() == 3
    finally:
        runner.shutdown()


def test_busy_runner_message(qtbot, tmp_path):
    _library, runner, panel = _setup(qtbot, tmp_path)
    try:
        runner.submit("Other job", slow_count, 50, 0.2)
        panel.start_button.click()
        assert "already running" in panel.result_label.text()
    finally:
        runner.shutdown()


def test_main_window_wires_panel(qtbot, tmp_path):
    project, _ids = labeled_project(tmp_path, (12,))
    library = make_library(tmp_path, source_project=tmp_path / "missing_source")
    window = MainWindow(project, library=library, device=GPU)
    qtbot.addWidget(window)
    try:
        panel = window.finetune_workspace.findChild(FineTunePanel)
        assert panel is not None
        panel.job_fn = fake_fine_tune
        panel.confirm = lambda message: True
        rows = window.models_tab.table.rowCount()
        with qtbot.waitSignal(panel.modelAdded, timeout=WAIT):
            panel.start_button.click()
        qtbot.waitUntil(lambda: window.models_tab.table.rowCount() == rows + 1, timeout=WAIT)
    finally:
        window.jobs.shutdown()
