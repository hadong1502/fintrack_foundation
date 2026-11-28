"""End-to-end acceptance test for ticket #25 (Kinematics: README and end-to-end check), part of #16: a real main
window driven through the whole Kinematics flow (#16 Testing Decisions, seam 5). Characterization: every step already
exists, so this passes before #25 lands."""

from __future__ import annotations

import pandas as pd
from kinematics_pose_helpers import T, add_run, add_video, write_fintrack_output
from PySide6.QtCore import Qt

from fintrack.core import Project
from fintrack.core.kinematics import library

WAIT = 8000
RUN = "2026-01-02T10:00:00+01:00"


def _row_texts(tab):
    return [tab.table.row_text(i) for i in range(tab.table.row_count())]


def test_whole_kinematics_flow_from_run_output_to_export_and_reopen(qtbot, tmp_path):
    from fintrack.ui import MainWindow

    project = Project.create(tmp_path / "proj")
    vid = add_video(project, tmp_path / "vids", "fish.avi")
    out_dir = tmp_path / "run_out"
    pose = write_fintrack_output(out_dir, "fish.avi", fps=40.0)
    add_run(project, RUN, out_dir, {vid: True})

    window = MainWindow(project)
    qtbot.addWidget(window)
    tab = window.kinematics_tab

    # the run's pose file is listed; tick it
    assert [e.path for e in tab.files_panel.entries()] == [pose]
    tab.files_panel.set_ticked(pose, True)

    # library entries theta_i and D_i through the "From library..." button
    lib = library()
    tab.table.choose_library_entries = lambda entries: [lib[0], lib[6]]
    qtbot.mouseClick(tab.table.library_button, Qt.LeftButton)
    tab.table.check_now()
    texts_before = _row_texts(tab)
    assert tab.table.row_count() == 3 + 3  # 3 pinned rows + theta + L + D

    # select the theta row: 9 curves for the file
    theta_row = next(i for i, t in enumerate(texts_before) if t.startswith("theta"))
    tab.table.select_row(theta_row)
    qtbot.waitUntil(lambda: len(tab.plot.curve_labels()) == 9, timeout=WAIT)

    # the sketch shows the ticked file's pose with an angle item
    assert tab.sketch.pose_box.count() == 2
    tab.sketch.pose_box.setCurrentIndex(1)
    assert tab.sketch.shown_frame() is not None
    assert "angle" in [item.kind for item in tab.sketch.drawn_items()]

    # export
    folder = tmp_path / "exported"
    tab.choose_export_folder = lambda suggested: str(folder)
    written = tab.export()
    # UX round (user decision): Export also writes the variable list
    expected = ["fish_kinematics.csv", "fish_kinematics.json", "kinematics_summary.csv", "kinematics_variables.csv",
                "kinematics_variables.fintrack-vars"]
    assert sorted(p.name for p in written) == expected
    assert sorted(p.name for p in folder.iterdir()) == expected
    table = pd.read_csv(folder / "fish_kinematics.csv")
    expected_cols = [f"theta_{i}" for i in range(1, 10)] + ["L"] + [f"D_{i}" for i in range(1, 10)]
    assert all(c in table.columns for c in expected_cols)
    assert len(table) == T

    # close and reopen the project in a new window
    folder_proj = project.folder
    window.close()
    project.close()
    reopened = MainWindow(Project.open(folder_proj))
    qtbot.addWidget(reopened)
    tab2 = reopened.kinematics_tab
    assert _row_texts(tab2) == texts_before
    assert [(e.path, e.ticked) for e in tab2.files_panel.entries()] == [(pose, True)]
