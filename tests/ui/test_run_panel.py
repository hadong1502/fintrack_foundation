"""Run panel on the Annotate tab: Run/Cancel, progress, results, job status and history (ticket #12 task 4).

Spec: #12, user stories 32-37 and 63-65. Jobs run in a spawned process (job_helpers.fake_annotate stands in for
run_annotation), so every test that starts one shuts the runner down in `finally`.
Attribute names `job_fn`, `choose_folder` and `confirm` on RunPanel mirror its constructor arguments.
"""

from __future__ import annotations

import os
from functools import partial

from fakes import FakePredictor
from job_helpers import boom_any, coop_heartbeat, fake_annotate, fake_annotate_slow_second, slow_count
from synthetic import write_avi

from fintrack.core import JobStatus, ModelLibrary, Project, write_model_package
from fintrack.ui import MainWindow, RunPanel

WAIT = 60000  # ms; a spawned job process needs a few seconds to import


def _library(tmp_path, name="m1"):
    lib = ModelLibrary(tmp_path / "lib")
    src = tmp_path / f"src_{name}"
    src.mkdir(parents=True, exist_ok=True)
    (src / "weights.bin").write_bytes(b"weights")
    (src / "config.txt").write_bytes(b"method: dummy\n")
    pkg = tmp_path / "pkgs" / name
    pkg.parent.mkdir(parents=True, exist_ok=True)
    write_model_package(pkg, name=name, weights=src / "weights.bin", config=src / "config.txt")
    lib.import_package(pkg)
    lib.set_default(name)
    return lib


def _setup(qtbot, tmp_path, *, tick=True, delay=None):
    project = Project.create(tmp_path / "proj")
    ids = project.add_videos([write_avi(tmp_path / f"v{i}.avi") for i in range(2)])
    window = MainWindow(project, library=_library(tmp_path))
    qtbot.addWidget(window)
    workspace = window.annotate_workspace
    panel = workspace.run_panel
    assert isinstance(panel, RunPanel)
    out = tmp_path / "out"
    panel.job_fn = fake_annotate if delay is None else partial(fake_annotate, delay=delay)
    panel.choose_folder = lambda: str(out)
    panel.confirm = lambda message: True
    workspace.demo_panel._factory = lambda info, device: FakePredictor()
    if tick:
        workspace.videos.set_ticked(ids)
    return window, project, ids, panel, out


def _run_to_end(qtbot, window, panel):
    panel.run_button.click()
    qtbot.waitUntil(lambda: window.jobs.status is not JobStatus.RUNNING, timeout=WAIT)
    qtbot.waitUntil(lambda: panel.results_list.count() > 0, timeout=WAIT)


def test_run_disabled_without_ticked_videos(qtbot, tmp_path):
    window, _project, _ids, panel, _out = _setup(qtbot, tmp_path, tick=False)
    try:
        assert not panel.run_button.isEnabled() and "Tick" in panel.status_label.text()
    finally:
        window.jobs.shutdown()


def test_run_writes_outputs_and_shows_results(qtbot, tmp_path):
    window, _project, _ids, panel, out = _setup(qtbot, tmp_path)
    try:
        _run_to_end(qtbot, window, panel)
        rows = [panel.results_list.item(i).text() for i in range(panel.results_list.count())]
        assert window.jobs.status is JobStatus.DONE
        assert len(rows) == 2 and all("ok" in r for r in rows)
        assert (out / "v0_fintrack.csv").exists() and (out / "v1_fintrack.csv").exists()
    finally:
        window.jobs.shutdown()


def test_progress_bars_reach_100(qtbot, tmp_path):
    window, _project, _ids, panel, _out = _setup(qtbot, tmp_path)
    try:
        _run_to_end(qtbot, window, panel)
        assert panel.overall_progress.value() == 100
    finally:
        window.jobs.shutdown()


def test_cancel_button_cancels(qtbot, tmp_path):
    window, _project, _ids, panel, _out = _setup(qtbot, tmp_path, delay=1.0)
    try:
        panel.run_button.click()
        panel.cancel_button.click()
        qtbot.waitUntil(lambda: window.jobs.status is JobStatus.CANCELLED, timeout=WAIT)
        qtbot.waitUntil(lambda: "Cancelled" in panel.status_label.text(), timeout=WAIT)
        qtbot.waitUntil(lambda: "cancelled" in window.job_label.text(), timeout=WAIT)
        assert window.jobs.status is JobStatus.CANCELLED
    finally:
        window.jobs.shutdown()


def test_second_job_refused(qtbot, tmp_path):
    window, _project, _ids, panel, out = _setup(qtbot, tmp_path)
    try:
        window.jobs.submit("Slow job", slow_count, 100, 0.2)
        panel.run_button.click()
        assert "already running" in panel.status_label.text()
        assert not list(out.glob("*.csv"))
    finally:
        window.jobs.shutdown()


def test_demo_works_during_job(qtbot, tmp_path):
    window, _project, ids, _panel, _out = _setup(qtbot, tmp_path)
    try:
        window.jobs.submit("Slow job", slow_count, 100, 0.2)
        workspace = window.annotate_workspace
        workspace.videos.set_current(ids[0])
        workspace.demo_panel.demo_button.click()
        assert workspace.demo_panel.overlay.visible
    finally:
        window.jobs.shutdown()


def test_status_bar_shows_job(qtbot, tmp_path):
    window, _project, _ids, panel, _out = _setup(qtbot, tmp_path, delay=0.5)
    try:
        panel.run_button.click()
        qtbot.waitUntil(lambda: "Annotation run" in window.job_label.text(), timeout=WAIT)
        qtbot.waitUntil(lambda: "done (2 ok, 0 failed)" in window.job_label.text(), timeout=WAIT)
        assert "Annotation run: done (2 ok, 0 failed)" in window.job_label.text()
    finally:
        window.jobs.shutdown()


def test_existing_outputs_need_confirmation(qtbot, tmp_path):
    window, _project, _ids, panel, out = _setup(qtbot, tmp_path)
    try:
        out.mkdir()
        (out / "v0_fintrack.h5").write_bytes(b"old")
        panel.confirm = lambda message: False
        panel.run_button.click()
        assert window.jobs.status is JobStatus.IDLE
    finally:
        window.jobs.shutdown()


def test_option_boxes_saved(qtbot, tmp_path):
    window, project, _ids, panel, _out = _setup(qtbot, tmp_path)
    try:
        panel.labeled_video_box.click()
        assert Project.open(project.folder).annotation_settings().labeled_video is True
    finally:
        window.jobs.shutdown()


def test_run_recorded_in_history(qtbot, tmp_path):
    window, project, _ids, panel, out = _setup(qtbot, tmp_path)
    try:
        _run_to_end(qtbot, window, panel)
        record = project.run_history()[-1]
        assert record["output_dir"] == str(out)
        assert len(record["results"]) == 2
    finally:
        window.jobs.shutdown()


def test_finetune_has_no_run_panel(qtbot, tmp_path):
    window, _project, _ids, _panel, _out = _setup(qtbot, tmp_path)
    try:
        assert window.finetune_workspace.run_panel is None
        assert isinstance(window.annotate_workspace.run_panel, RunPanel)
    finally:
        window.jobs.shutdown()


def test_closing_window_ends_running_job(qtbot, tmp_path):
    """Task 1 review: MainWindow.closeEvent must call jobs.shutdown(); the job process is gone within 15 s."""
    project = Project.create(tmp_path / "proj")
    window = MainWindow(project, library=_library(tmp_path))
    window.show()  # not registered with qtbot: closing deletes the window (WA_DeleteOnClose)
    jobs = window.jobs
    hb, pid_file = tmp_path / "hb.txt", tmp_path / "pid.txt"
    try:
        jobs.submit("Slow job", coop_heartbeat, str(hb), str(pid_file))
        qtbot.waitUntil(lambda: hb.exists(), timeout=WAIT)
        window.close()
        qtbot.waitUntil(lambda: jobs.status is not JobStatus.RUNNING, timeout=15000)
        first = os.stat(hb).st_mtime_ns  # a live process rewrites the heartbeat every 0.2 s
        qtbot.wait(1000)
        assert os.stat(hb).st_mtime_ns == first
    finally:
        jobs.shutdown()


# --- fix round 1 (review of Task 4) ---------------------------------------------------------------------------

def _wait_progress(qtbot, window):
    qtbot.waitUntil(lambda: window.jobs.progress is not None and window.jobs.progress.fraction > 0, timeout=WAIT)


def test_could_not_start_shows_error(qtbot, tmp_path):
    window, _project, _ids, panel, _out = _setup(qtbot, tmp_path)
    try:
        panel.job_fn = lambda progress, cancel, *a: 1  # a lambda cannot be pickled for the job process
        panel.run_button.click()
        assert "Could not start the job:" in panel.status_label.text()
        assert window.jobs.status is JobStatus.IDLE
        assert panel.run_button.isEnabled()
    finally:
        window.jobs.shutdown()


def test_cancelled_run_recorded_with_finished_videos(qtbot, tmp_path):
    window, project, _ids, panel, out = _setup(qtbot, tmp_path)
    try:
        panel.job_fn = fake_annotate_slow_second
        panel.run_button.click()
        _wait_progress(qtbot, window)
        panel.cancel_button.click()
        qtbot.waitUntil(lambda: window.jobs.status is JobStatus.CANCELLED, timeout=WAIT)
        qtbot.waitUntil(lambda: panel.results_list.count() == 2, timeout=WAIT)
        rows = [panel.results_list.item(i).text() for i in range(2)]
        assert "v0.avi: ok" == rows[0] and rows[1] == "v1.avi: cancelled"
        record = project.run_history()[-1]
        assert record["status"] == "cancelled" and record["error"] is None
        assert [r["ok"] for r in record["results"]] == [True, False]
        assert (out / "v0_fintrack.csv").exists() and not (out / "v1_fintrack.csv").exists()
    finally:
        window.jobs.shutdown()


def test_failed_job_recorded_and_shown(qtbot, tmp_path):
    window, project, _ids, panel, _out = _setup(qtbot, tmp_path)
    try:
        panel.job_fn = boom_any
        panel.run_button.click()
        qtbot.waitUntil(lambda: "boom" in panel.status_label.text(), timeout=WAIT)
        qtbot.waitUntil(lambda: "failed - boom" in window.job_label.text(), timeout=WAIT)
        record = project.run_history()[-1]
        assert record["status"] == "failed" and "boom" in record["error"]
        assert panel.run_button.isEnabled() and not panel.cancel_button.isEnabled()
    finally:
        window.jobs.shutdown()


def test_confirmed_overwrite_runs(qtbot, tmp_path):
    window, _project, _ids, panel, out = _setup(qtbot, tmp_path)
    try:
        out.mkdir()
        (out / "v0_fintrack.csv").write_text("old")
        asked = []
        panel.confirm = lambda message: asked.append(message) or True
        _run_to_end(qtbot, window, panel)
        assert len(asked) == 1 and "1 output files already exist" in asked[0]
        assert window.jobs.status is JobStatus.DONE
        assert (out / "v0_fintrack.csv").read_text() == "frame,x,y\n"
    finally:
        window.jobs.shutdown()


def test_history_save_error_still_finishes(qtbot, tmp_path):
    window, project, _ids, panel, _out = _setup(qtbot, tmp_path)
    try:
        def broken(record):
            raise OSError("disk full")

        project.add_run = broken
        finished = []
        panel.jobFinished.connect(finished.append)
        panel.run_button.click()
        qtbot.waitUntil(lambda: len(finished) == 1, timeout=WAIT)
        assert "Could not save run history: disk full" in panel.status_label.text()
        assert panel.run_button.isEnabled()
    finally:
        window.jobs.shutdown()


def test_job_label_lifecycle(qtbot, tmp_path):
    window, _project, _ids, panel, _out = _setup(qtbot, tmp_path, delay=0.5)
    try:
        assert window.job_label.text() == "Job: idle"
        panel.run_button.click()
        qtbot.waitUntil(lambda: "Annotation run: " in window.job_label.text() and " - " in window.job_label.text(),
                        timeout=WAIT)
        qtbot.waitUntil(lambda: "done (2 ok, 0 failed)" in window.job_label.text(), timeout=WAIT)
        qtbot.wait(400)
        assert window.job_label.text() == "Annotation run: done (2 ok, 0 failed)"
        assert not window._job_timer.isActive()
    finally:
        window.jobs.shutdown()
