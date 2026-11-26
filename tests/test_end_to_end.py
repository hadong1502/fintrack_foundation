"""End-to-end check through the app on one real lab video with the base model (ticket #14; #1).

A temporary project holds the video; a MainWindow with a temporary model library (holding the base package) runs a
demo run on one frame (12 points drawn) and then an annotation run of the whole video through the window's JobRunner
(a real child process). The three output files are checked, and nothing may be written next to the video.

Video: env FINTRACK_E2E_VIDEO, else the default lab video (read-only; 103 frames). Skipped when the video or the
base package (FINTRACK_BASE_PACKAGE) is missing. The duration is reported as the `duration_s` test property.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import time
from pathlib import Path

import pandas as pd
import pytest
from PySide6.QtCore import Qt

from fintrack.core import KEYPOINTS, JobStatus, ModelLibrary, Project, select_device
from fintrack.ui import MainWindow

pytestmark = [pytest.mark.model, pytest.mark.slow]

DEFAULT_VIDEO = (
    "S:/coding/trapani_lab/new_code/dlc/new_data_dlc_100f_20260402_061312-HD-2026-04-02/videos/"
    "AX_240913_myoChR2_5d_1_R10_000000.avi"
)
DEFAULT_N_FRAMES = 103
WAIT = 20 * 60 * 1000  # ms; real model on a CPU-only PC


def _video() -> Path:
    path = Path(os.environ.get("FINTRACK_E2E_VIDEO", DEFAULT_VIDEO))
    if not path.is_file():
        pytest.skip(f"end-to-end video not found: {path} (set FINTRACK_E2E_VIDEO)")
    return path


def _listing(folder: Path) -> dict[str, tuple[int, int]]:
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in folder.iterdir()}


@pytest.fixture
def _clear_read_only(tmp_path):
    # The imported base package is read-only; let pytest delete it afterwards (Windows refuses read-only files).
    yield
    for dirpath, dirnames, filenames in os.walk(tmp_path):
        for entry in dirnames + filenames:
            try:
                os.chmod(os.path.join(dirpath, entry), stat.S_IWRITE | stat.S_IREAD)
            except OSError:
                pass


def test_demo_then_annotation_run_writes_the_outputs(qtbot, tmp_path, base_package_dir, record_property, _clear_read_only):
    video = _video()
    before = _listing(video.parent)
    started = time.perf_counter()

    project = Project.create(tmp_path / "proj")
    [vid] = project.add_videos([video])
    n_frames = project.video(vid).n_frames
    library = ModelLibrary(tmp_path / "lib")
    model = library.import_package(base_package_dir)
    window = MainWindow(project, library=library, device=select_device())
    qtbot.addWidget(window)
    try:
        workspace = window.annotate_workspace

        # demo run on one frame
        workspace.videos.set_current(vid)
        demo = workspace.demo_panel
        demo.demo_button.click()
        dots = [i for i in demo.overlay.items if i.data(Qt.ItemDataRole.UserRole) in KEYPOINTS]
        assert demo.overlay.visible and len(dots) == 12

        # annotation run of the video, through the window's JobRunner
        out = tmp_path / "out"
        panel = workspace.run_panel
        panel.choose_folder = lambda: str(out)
        panel.confirm = lambda message: True
        workspace.videos.set_ticked([vid])
        panel.run_button.click()
        qtbot.waitUntil(lambda: window.jobs.status is not JobStatus.RUNNING, timeout=WAIT)
        qtbot.waitUntil(lambda: panel.results_list.count() > 0, timeout=WAIT)
        assert window.jobs.status is JobStatus.DONE

        stem = video.stem
        h5, csv, record_file = (out / f"{stem}_fintrack{ext}" for ext in (".h5", ".csv", ".json"))
        assert h5.is_file() and csv.is_file() and record_file.is_file()

        for table in (pd.read_hdf(h5, "df_with_missing"), pd.read_csv(csv, header=[0, 1, 2], index_col=0)):
            assert len(table) == n_frames
            assert table.shape[1] == len(KEYPOINTS) * 3
            assert set(table.columns.get_level_values(1)) == set(KEYPOINTS)
            assert set(table.columns.get_level_values(2)) == {"x", "y", "likelihood"}
        if "FINTRACK_E2E_VIDEO" not in os.environ:
            assert n_frames == DEFAULT_N_FRAMES

        record = json.loads(record_file.read_text(encoding="utf-8"))
        assert record["model"]["name"] == model.name
        assert {"recipe", "fps", "n_frames"} <= set(record) and "filters" in record["settings"]
        assert record["n_frames"] == n_frames
        assert record["fps"] == pytest.approx(project.video(vid).fps, rel=1e-3)
    finally:
        window.jobs.shutdown()
        window.close()
        duration = time.perf_counter() - started
        record_property("duration_s", round(duration, 1))
        print(f"end-to-end duration: {duration:.1f} s")
    assert _listing(video.parent) == before  # nothing written next to the video
