"""The full base training set folder from Settings is used by the Fine-tune panel (#14)."""

from __future__ import annotations

from finetune_fakes import fake_dlc_project, labeled_project, make_library
from PySide6.QtCore import Qt

from fintrack.core import AppSettings, DeviceInfo, JobRunner, save_settings
from fintrack.ui import FineTunePanel
from fintrack.ui.workspace import VideoWorkspace

GPU = DeviceInfo("cuda:0", "Fake GPU")


def _setup(qtbot, tmp_path):
    project, _ids = labeled_project(tmp_path, (12,))
    library = make_library(tmp_path, source_project=tmp_path / "missing_source")
    runner = JobRunner()
    workspace = VideoWorkspace(project, library=library, device=GPU, selection=True, runner=runner)
    qtbot.addWidget(workspace)
    panel = FineTunePanel(workspace, library, runner, GPU)
    qtbot.addWidget(panel)
    return runner, panel


def _full_item(panel):
    i = next(i for i in range(panel.data_combo.count()) if panel.data_combo.itemData(i) == "full")
    return panel.data_combo.model().item(i), i


def test_greyed_reason_names_the_saved_folder(qtbot, tmp_path):
    saved = tmp_path / "nowhere"
    save_settings(AppSettings(full_set_dir=str(saved)))
    runner, panel = _setup(qtbot, tmp_path)
    try:
        _item, i = _full_item(panel)
        assert str(saved) in panel.data_combo.itemData(i, Qt.ItemDataRole.ToolTipRole)
    finally:
        runner.shutdown()


def test_valid_saved_folder_enables_full_option(qtbot, tmp_path):
    # The library's own source project is missing, so only the saved folder can enable the option.
    save_settings(AppSettings(full_set_dir=str(fake_dlc_project(tmp_path / "dlc"))))
    runner, panel = _setup(qtbot, tmp_path)
    try:
        item, _i = _full_item(panel)
        assert item.isEnabled()
    finally:
        runner.shutdown()


def test_full_choice_plans_with_the_saved_folder(qtbot, tmp_path):
    # fake_dlc_project trains on 4 rows; the replay set has 6 frames, so "4 extra frames" proves the folder used.
    save_settings(AppSettings(full_set_dir=str(fake_dlc_project(tmp_path / "dlc"))))
    runner, panel = _setup(qtbot, tmp_path)
    try:
        _item, i = _full_item(panel)
        panel.data_combo.setCurrentIndex(i)
        assert "4 extra frames" in panel.summary_label.text()
    finally:
        runner.shutdown()


def test_changed_setting_applies_on_the_next_refresh(qtbot, tmp_path):
    runner, panel = _setup(qtbot, tmp_path)
    try:
        item, _i = _full_item(panel)
        assert not item.isEnabled()
        save_settings(AppSettings(full_set_dir=str(fake_dlc_project(tmp_path / "dlc"))))
        panel.refresh_models()
        item, _i = _full_item(panel)
        assert item.isEnabled()
    finally:
        runner.shutdown()
