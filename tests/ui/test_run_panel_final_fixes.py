"""Final review fixes for ticket #12: close confirmation (I3), history at submit (M1), busy check (M2), row texts (M3, M4),
time estimate (M5) and job arguments (M6)."""

from __future__ import annotations

import json
from functools import partial

from fakes import FakePredictor
from job_helpers import coop_heartbeat, fake_annotate, fake_annotate_slow_second, record_args
from synthetic import write_avi

from fintrack.core import AdjustmentRecipe, DeviceInfo, JobStatus, Progress, Project
from fintrack.core.annotate import VideoResult
from fintrack.ui import MainWindow
from test_run_panel import WAIT, _library, _run_to_end, _setup, _wait_progress


# --- I3: closing mid-run --------------------------------------------------------------------------------

def _closing_window(qtbot, tmp_path):
    project = Project.create(tmp_path / "proj")
    ids = project.add_videos([write_avi(tmp_path / "v0.avi"), write_avi(tmp_path / "v1.avi")])
    window = MainWindow(project, library=_library(tmp_path))
    window.show()  # closing deletes the window (WA_DeleteOnClose), so it is not registered with qtbot
    panel = window.annotate_workspace.run_panel
    panel.job_fn = fake_annotate_slow_second
    panel.choose_folder = lambda: str(tmp_path / "out")
    panel.confirm = lambda message: True
    window.annotate_workspace.demo_panel._factory = lambda info, device: FakePredictor()
    window.annotate_workspace.videos.set_ticked(ids)
    return window, project, panel


def test_close_declined_keeps_window_and_job(qtbot, tmp_path):
    window, project, panel = _closing_window(qtbot, tmp_path)
    asked = []
    window.confirm_close = lambda message: asked.append(message) or False
    try:
        panel.run_button.click()
        _wait_progress(qtbot, window)
        closed = window.close()
        assert (closed, window.isVisible(), window.jobs.status, project.run_history()) == (
            False, True, JobStatus.RUNNING, [])
        assert asked == ["An annotation run is in progress. Stop it and quit?"]
    finally:
        window.jobs.shutdown()


def test_close_confirmed_ends_job_and_records_cancelled(qtbot, tmp_path):
    window, project, panel = _closing_window(qtbot, tmp_path)
    window.confirm_close = lambda message: True
    jobs = window.jobs
    try:
        panel.run_button.click()
        _wait_progress(qtbot, window)
        assert window.close() is True
        assert jobs.status is not JobStatus.RUNNING
        history = project.run_history()
        assert [r["status"] for r in history] == ["cancelled"]
    finally:
        jobs.shutdown()


def test_close_without_job_does_not_ask(qtbot, tmp_path):
    window, _project, _panel = _closing_window(qtbot, tmp_path)
    window.confirm_close = lambda message: (_ for _ in ()).throw(AssertionError("asked"))
    assert window.close() is True


# --- M1, M2 ---------------------------------------------------------------------------------------------

def test_history_records_settings_at_submit_not_finish(qtbot, tmp_path):
    window, project, _ids, panel, _out = _setup(qtbot, tmp_path)
    try:
        panel.job_fn = fake_annotate_slow_second
        panel.run_button.click()
        _wait_progress(qtbot, window)
        started = project.annotation_settings()
        filter_panel = window.annotate_workspace.filter_panel
        filter_panel.speed_box.setChecked(True)  # changed while the job runs
        assert project.annotation_settings() != started
        panel.cancel_button.click()
        qtbot.waitUntil(lambda: window.jobs.status is JobStatus.CANCELLED, timeout=WAIT)
        qtbot.waitUntil(lambda: len(project.run_history()) == 1, timeout=WAIT)
        assert project.run_history()[0]["settings"] == started.to_dict()
    finally:
        window.jobs.shutdown()


def test_run_while_job_running_opens_no_dialog(qtbot, tmp_path):
    window, _project, _ids, panel, _out = _setup(qtbot, tmp_path)
    try:
        window.jobs.submit("Fine-tune", coop_heartbeat, str(tmp_path / "hb"), str(tmp_path / "pid"))

        def never():
            raise AssertionError("choose_folder was called")

        panel.choose_folder = never
        panel.run()
        assert "already running" in panel.status_label.text() and "Fine-tune" in panel.status_label.text()
    finally:
        window.jobs.shutdown()


# --- M3, M4 ---------------------------------------------------------------------------------------------

def test_duplicate_file_names_are_distinguishable(qtbot, tmp_path):
    project = Project.create(tmp_path / "proj")
    ids = project.add_videos([write_avi(tmp_path / "a" / "v.avi"), write_avi(tmp_path / "b" / "v.avi")])
    window = MainWindow(project, library=_library(tmp_path))
    qtbot.addWidget(window)
    workspace = window.annotate_workspace
    panel = workspace.run_panel
    panel.job_fn = partial(fake_annotate, delay=0.05)
    panel.choose_folder = lambda: str(tmp_path / "out")
    workspace.demo_panel._factory = lambda info, device: FakePredictor()
    workspace.videos.set_ticked(ids)
    try:
        _run_to_end(qtbot, window, panel)
        qtbot.waitUntil(lambda: panel.results_list.count() == 2, timeout=WAIT)
        rows = [panel.results_list.item(i).text() for i in range(2)]
        assert rows == ["v: ok", "v_2: ok"]
    finally:
        window.jobs.shutdown()


def test_row_texts(qtbot, tmp_path):
    window, _project, _ids, panel, _out = _setup(qtbot, tmp_path)
    try:
        panel._videos = [tmp_path / "v0.avi", tmp_path / "v1.avi", tmp_path / "v2.avi"]
        panel._folder = str(tmp_path / "out")
        panel._show_results([
            VideoResult(panel._videos[0], True, (), "3 unreadable frames"),
            VideoResult(panel._videos[1], False, error="cancelled"),
            VideoResult(panel._videos[2], False, error="Video file not found"),
        ])
        rows = [panel.results_list.item(i).text() for i in range(3)]
        assert rows == [
            "v0.avi: ok - 3 unreadable frames", "v1.avi: cancelled", "v2.avi: failed - Video file not found"]
    finally:
        window.jobs.shutdown()


# --- M5: time estimate ----------------------------------------------------------------------------------

class _FakeRunner:
    name = "Annotation run"
    status = JobStatus.RUNNING

    def __init__(self):
        self.progress = None

    def cancel(self):
        pass

    def submit(self, *args, **kwargs):
        pass


def test_time_estimate_shown_after_five_percent(qtbot, tmp_path):
    window, _project, _ids, panel, _out = _setup(qtbot, tmp_path)
    try:
        fake = _FakeRunner()
        panel.runner = fake
        now = [100.0]
        panel.clock = lambda: now[0]
        panel.run()
        panel._timer.stop()
        fake.progress = Progress(0.02, "Video 1/2 a.avi: frame 2/100")
        panel._poll()
        early = panel.status_label.text()
        now[0] = 160.0
        fake.progress = Progress(0.10, "Video 1/2 a.avi: frame 10/100")
        panel._poll()  # first message at 0.02 -> 0.10 took 60 s: 0.90 left is 675 s
        late = panel.status_label.text()
        assert ("left" in early, late) == (False, "Video 1/2 a.avi: frame 10/100 - about 11 min left")
    finally:
        window.jobs.shutdown()


# --- M6: what the panel passes to the job ---------------------------------------------------------------

def test_panel_passes_recipes_settings_and_device_to_job(qtbot, tmp_path):
    window, project, ids, panel, out = _setup(qtbot, tmp_path)
    window.device = None
    panel.device = DeviceInfo("cpu", "CPU")
    recipe = AdjustmentRecipe(crop=(1, 2, 30, 20), contrast=1.5)
    project.set_recipe([ids[0]], recipe)
    fp = window.annotate_workspace.filter_panel
    fp.cutoff_box.setChecked(True)
    fp.cutoff_spin.setValue(0.4)
    fp.speed_box.setChecked(True)
    fp.speed_spin.setValue(55.0)
    dump = tmp_path / "args.json"
    panel.job_fn = partial(record_args, out_path=str(dump))
    try:
        panel.run_button.click()
        qtbot.waitUntil(lambda: window.jobs.status is not JobStatus.RUNNING, timeout=WAIT)
        qtbot.waitUntil(lambda: dump.exists(), timeout=WAIT)
        got = json.loads(dump.read_text())
        assert got["videos"][0][1] == recipe.to_dict()
        assert got["videos"][1][1] == project.recipe(ids[1]).to_dict()
        assert [v[0] for v in got["videos"]] == [str(tmp_path / "v0.avi"), str(tmp_path / "v1.avi")]
        assert got["settings"] == project.annotation_settings().to_dict()
        assert got["settings"]["filters"]["likelihood_cutoff"] == 0.4 and got["settings"]["filters"]["max_speed"] == 55.0
        assert (got["device"], got["output_dir"], got["model"]) == ("cpu", str(out), "m1")
    finally:
        window.jobs.shutdown()
