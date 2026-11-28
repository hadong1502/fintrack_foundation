"""Acceptance tests for ticket #24 (Kinematics: export), part of #16: the Export button of the Kinematics tab in a
real main window (#16 user stories 67-72)."""

from __future__ import annotations

from pathlib import Path

from kinematics_pose_helpers import write_dlc
from PySide6.QtCore import Qt

from fintrack.core import Project

A = "a = angle(v_inv, p_t6 - p_sb)"
BAD = "bad = p_t6 + p_sb"


def _tab(qtbot, tmp_path, *, ticked=True):
    from fintrack.ui import MainWindow

    window = MainWindow(Project.create(tmp_path / "p"))
    qtbot.addWidget(window)
    tab = window.kinematics_tab
    tab.files_panel.ask_fps = lambda p: 100.0
    (tmp_path / "poses").mkdir()
    path = write_dlc(tmp_path / "poses" / "fish1_fintrack.h5")
    tab.files_panel.add_files([path])
    tab.files_panel.set_ticked(path, ticked)
    return tab


def _with_row(qtbot, tmp_path, text=A, *, ticked=True):
    tab = _tab(qtbot, tmp_path, ticked=ticked)
    tab.table.add_row(text)
    tab.table.check_now()
    return tab


def _click(qtbot, tab):
    qtbot.mouseClick(tab.export_button, Qt.LeftButton)


def test_export_button_writes_files_for_a_ticked_file(qtbot, tmp_path):
    # #16 user story 67: one ticked file -> its csv, its json and the summary
    tab = _with_row(qtbot, tmp_path)
    out = tmp_path / "out"
    tab.choose_export_folder = lambda suggested: str(out)
    _click(qtbot, tab)
    assert (sorted(p.name for p in out.iterdir()) if out.is_dir() else None) == [
        "fish1_kinematics.csv", "fish1_kinematics.json", "kinematics_summary.csv", "kinematics_variables.csv",
        "kinematics_variables.fintrack-vars"]  # UX round (user decision): + the variable list


def test_export_message_starts_with_exported_on_success(qtbot, tmp_path):
    # #16 user story 67
    tab = _with_row(qtbot, tmp_path)
    tab.choose_export_folder = lambda suggested: str(tmp_path / "out")
    _click(qtbot, tab)
    assert tab.export_message.text().startswith("Exported")


def test_export_returns_the_written_paths(qtbot, tmp_path):
    # #16 user story 67
    tab = _with_row(qtbot, tmp_path)
    out = tmp_path / "out"
    tab.choose_export_folder = lambda suggested: str(out)
    assert [p.name for p in tab.export()] == [  # UX round (user decision): + the variable list
        "fish1_kinematics.csv", "fish1_kinematics.json", "kinematics_variables.csv", "kinematics_variables.fintrack-vars",
        "kinematics_summary.csv"]


def test_chooser_is_offered_the_folder_of_the_first_ticked_file(qtbot, tmp_path):
    # #16 user story 67
    tab = _with_row(qtbot, tmp_path)
    seen = []
    tab.choose_export_folder = lambda suggested: (seen.append(suggested), str(tmp_path / "out"))[1]
    _click(qtbot, tab)
    assert [Path(s) for s in seen] == [tmp_path / "poses"]


def test_cancelling_the_folder_dialog_writes_nothing(qtbot, tmp_path):
    # #16 user story 67
    tab = _with_row(qtbot, tmp_path)
    tab.choose_export_folder = lambda suggested: None
    assert tab.export() == [] and not (tmp_path / "out").exists()


def test_cancelling_the_folder_dialog_via_the_button_writes_nothing(qtbot, tmp_path):
    # #16 user story 67: the button must reach export() (which asks the chooser) without error
    tab = _with_row(qtbot, tmp_path)
    asked = []
    tab.choose_export_folder = lambda suggested: (asked.append(suggested), None)[1]
    _click(qtbot, tab)
    assert len(asked) == 1


def test_error_row_shows_cant_export_message(qtbot, tmp_path):
    # #16 user story 71
    tab = _with_row(qtbot, tmp_path, BAD)
    tab.choose_export_folder = lambda suggested: str(tmp_path / "out")
    _click(qtbot, tab)
    assert tab.export_message.text().startswith("Can't export:")


def test_error_row_does_not_open_the_folder_dialog(qtbot, tmp_path):
    # #16 user story 71
    tab = _with_row(qtbot, tmp_path, BAD)
    asked = []
    tab.choose_export_folder = lambda suggested: (asked.append(suggested), str(tmp_path / "out"))[1]
    tab.export()
    assert asked == []


def test_error_row_writes_nothing(qtbot, tmp_path):
    # #16 user story 71
    tab = _with_row(qtbot, tmp_path, BAD)
    tab.choose_export_folder = lambda suggested: str(tmp_path / "out")
    assert tab.export() == [] and not (tmp_path / "out").exists()


def test_no_ticked_file_says_to_tick_one(qtbot, tmp_path):
    # #16 user story 67
    tab = _with_row(qtbot, tmp_path, ticked=False)
    tab.choose_export_folder = lambda suggested: str(tmp_path / "out")
    _click(qtbot, tab)
    assert tab.export_message.text() == "Tick at least one pose file to export."


def test_no_ticked_file_writes_nothing(qtbot, tmp_path):
    # #16 user story 67
    tab = _with_row(qtbot, tmp_path, ticked=False)
    tab.choose_export_folder = lambda suggested: str(tmp_path / "out")
    assert tab.export() == [] and not (tmp_path / "out").exists()
