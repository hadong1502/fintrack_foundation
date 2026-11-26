"""Acceptance tests for the Settings tab (ticket #14; #1: settings stored per user and applied).

Widget names follow the decisions for #14: device_combo, full_set_edit, browse_button, full_set_status_label,
save_button, restore_button, status_label, choose_folder, settingsSaved. The default-filter editor uses the same
attribute names as FilterPanel (tail_chain_box, cutoff_box, cutoff_spin, action_box, speed_box, speed_spin,
gap_spin). Settings files live under tmp_path (autouse fixture in tests/conftest.py).
"""

from __future__ import annotations

from finetune_fakes import fake_dlc_project

from fintrack.core import (
    DEFAULT_FILTERS,
    AnnotationSettings,
    AppSettings,
    FilterSettings,
    Project,
    load_settings,
    save_settings,
    settings_path,
)
from fintrack.ui import MainWindow, SettingsTab

SAVED = AppSettings(
    device="cpu",
    full_set_dir="D:/nowhere/zf",
    default_annotation=AnnotationSettings(
        tail_chain=False,
        filters=FilterSettings(likelihood_cutoff=0.3, cutoff_action="remove", max_speed=40.0, max_gap=3),
    ),
)


def _tab(qtbot, library=None):
    tab = SettingsTab(library)
    qtbot.addWidget(tab)
    return tab


def _device_items(tab):
    return [(tab.device_combo.itemText(i), tab.device_combo.itemData(i)) for i in range(tab.device_combo.count())]


def _pick_device(tab, data):
    tab.device_combo.setCurrentIndex(next(i for i in range(tab.device_combo.count()) if tab.device_combo.itemData(i) == data))


# --- widgets and defaults -------------------------------------------------------------------------------------

def test_device_choices(qtbot):
    assert _device_items(_tab(qtbot)) == [("Automatic (GPU if available)", "auto"), ("GPU", "cuda"), ("CPU", "cpu")]


def test_fresh_tab_shows_defaults(qtbot):
    tab = _tab(qtbot)
    assert (tab.device_combo.currentData(), tab.full_set_edit.text()) == ("auto", "")


def test_fresh_tab_shows_default_filters(qtbot):
    tab = _tab(qtbot)
    assert (tab.tail_chain_box.isChecked(), tab.cutoff_box.isChecked(), tab.cutoff_spin.value(), tab.speed_box.isChecked()) == (
        True, True, DEFAULT_FILTERS.likelihood_cutoff, False,
    )


def test_tab_shows_saved_device_and_folder(qtbot):
    save_settings(SAVED)
    tab = _tab(qtbot)
    assert (tab.device_combo.currentData(), tab.full_set_edit.text()) == ("cpu", "D:/nowhere/zf")


def test_tab_shows_saved_filters(qtbot):
    save_settings(SAVED)
    tab = _tab(qtbot)
    f = SAVED.default_annotation.filters
    assert (
        tab.tail_chain_box.isChecked(), tab.cutoff_spin.value(), tab.action_box.currentData(),
        tab.speed_box.isChecked(), tab.speed_spin.value(), tab.gap_spin.value(),
    ) == (False, f.likelihood_cutoff, f.cutoff_action, True, f.max_speed, f.max_gap)


def test_settings_tab_replaces_the_placeholder_in_the_main_window(qtbot, tmp_path):
    from fintrack.core import ModelLibrary

    window = MainWindow(Project.create(tmp_path / "p"), library=ModelLibrary(tmp_path / "lib"))
    qtbot.addWidget(window)
    titles = [window.tabs.tabText(i) for i in range(window.tabs.count())]
    assert isinstance(window.tabs.widget(titles.index("Settings")), SettingsTab)


# --- folder status --------------------------------------------------------------------------------------------

def test_status_for_a_missing_folder(qtbot, tmp_path):
    save_settings(AppSettings(full_set_dir=str(tmp_path / "nowhere")))
    assert "folder not found" in _tab(qtbot).full_set_status_label.text()


def test_status_for_a_valid_dlc_project(qtbot, tmp_path):
    folder = fake_dlc_project(tmp_path / "dlc")
    save_settings(AppSettings(full_set_dir=str(folder)))
    text = _tab(qtbot).full_set_status_label.text()
    assert text.startswith("Found:") and str(folder) in text


def test_status_for_a_folder_that_is_not_a_dlc_project(qtbot, tmp_path):
    (tmp_path / "plain").mkdir()
    save_settings(AppSettings(full_set_dir=str(tmp_path / "plain")))
    assert "config.yaml" in _tab(qtbot).full_set_status_label.text()


def test_status_follows_the_edit_field(qtbot, tmp_path):
    tab = _tab(qtbot)
    tab.full_set_edit.setText(str(fake_dlc_project(tmp_path / "dlc")))
    assert tab.full_set_status_label.text().startswith("Found:")


def test_browse_puts_the_chosen_folder_in_the_edit_field(qtbot, tmp_path):
    tab = _tab(qtbot)
    tab.choose_folder = lambda: str(tmp_path / "picked")
    tab.browse_button.click()
    assert tab.full_set_edit.text() == str(tmp_path / "picked")


def test_cancelled_browse_keeps_the_edit_field(qtbot):
    tab = _tab(qtbot)
    tab.full_set_edit.setText("D:/keep")
    tab.choose_folder = lambda: None
    tab.browse_button.click()
    assert tab.full_set_edit.text() == "D:/keep"


# --- save and restore -----------------------------------------------------------------------------------------

def _fill(tab, folder):
    _pick_device(tab, "cuda")
    tab.full_set_edit.setText(str(folder))
    tab.tail_chain_box.setChecked(False)
    tab.cutoff_spin.setValue(0.25)
    tab.action_box.setCurrentIndex(tab.action_box.findData("remove"))
    tab.speed_box.setChecked(True)
    tab.speed_spin.setValue(35.0)
    tab.gap_spin.setValue(2)


def test_save_writes_the_settings(qtbot, tmp_path):
    tab = _tab(qtbot)
    _fill(tab, tmp_path / "set")
    tab.save_button.click()
    assert load_settings() == AppSettings(
        device="cuda",
        full_set_dir=str(tmp_path / "set"),
        default_annotation=AnnotationSettings(
            tail_chain=False,
            filters=FilterSettings(likelihood_cutoff=0.25, cutoff_action="remove", max_speed=35.0, max_gap=2),
        ),
    )


def test_save_reports_saved(qtbot):
    tab = _tab(qtbot)
    tab.save_button.click()
    assert tab.status_label.text() == "Saved."


def test_save_emits_the_settings(qtbot):
    tab = _tab(qtbot)
    _pick_device(tab, "cpu")
    with qtbot.waitSignal(tab.settingsSaved, timeout=2000) as blocker:
        tab.save_button.click()
    assert blocker.args == [AppSettings(device="cpu")]


def test_empty_folder_is_saved_as_none(qtbot):
    save_settings(SAVED)
    tab = _tab(qtbot)
    tab.full_set_edit.setText("")
    tab.save_button.click()
    assert load_settings().full_set_dir is None


def test_save_keeps_outputs_switched_off(qtbot):
    tab = _tab(qtbot)
    tab.save_button.click()
    a = load_settings().default_annotation
    assert (a.labeled_video, a.quality_report) == (False, False)


def test_saved_settings_are_restored_by_a_new_tab(qtbot, tmp_path):
    first = _tab(qtbot)
    _fill(first, tmp_path / "set")
    first.save_button.click()
    second = _tab(qtbot)
    assert (second.device_combo.currentData(), second.full_set_edit.text(), second.speed_spin.value()) == (
        "cuda", str(tmp_path / "set"), 35.0,
    )


def test_restore_defaults_resets_the_widgets(qtbot):
    save_settings(SAVED)
    tab = _tab(qtbot)
    tab.restore_button.click()
    f = DEFAULT_FILTERS
    assert (
        tab.device_combo.currentData(), tab.full_set_edit.text(), tab.tail_chain_box.isChecked(),
        tab.cutoff_spin.value(), tab.speed_box.isChecked(), tab.gap_spin.value(),
    ) == ("auto", "", True, f.likelihood_cutoff, False, f.max_gap)


def test_restore_defaults_then_save_stores_the_defaults(qtbot):
    save_settings(SAVED)
    tab = _tab(qtbot)
    tab.restore_button.click()
    tab.save_button.click()
    assert load_settings() == AppSettings()


def test_restore_button_label(qtbot):
    assert _tab(qtbot).restore_button.text() == "Restore defaults"


# --- validation and errors ------------------------------------------------------------------------------------

def test_invalid_device_shows_a_message_and_saves_nothing(qtbot):
    tab = _tab(qtbot)
    tab.device_combo.addItem("TPU", "tpu")
    _pick_device(tab, "tpu")
    tab.save_button.click()
    assert (tab.status_label.text() not in ("", "Saved."), settings_path().exists()) == (True, False)


def test_out_of_range_filter_shows_a_message_and_saves_nothing(qtbot):
    tab = _tab(qtbot)
    tab.cutoff_spin.setMaximum(5.0)  # the editor's own range would not allow this: validate_filters must catch it
    tab.cutoff_spin.setValue(2.0)
    tab.save_button.click()
    assert (tab.status_label.text() not in ("", "Saved."), settings_path().exists()) == (True, False)


def test_unwritable_settings_file_shows_the_error_without_raising(qtbot, tmp_path, monkeypatch):
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, not a folder")
    monkeypatch.setenv("FINTRACK_SETTINGS", str(blocker / "settings.json"))
    tab = _tab(qtbot)
    tab.save_button.click()
    assert tab.status_label.text() not in ("", "Saved.")


def test_failed_save_does_not_emit_settings_saved(qtbot):
    tab = _tab(qtbot)
    tab.device_combo.addItem("TPU", "tpu")
    _pick_device(tab, "tpu")
    emitted = []
    tab.settingsSaved.connect(emitted.append)
    tab.save_button.click()
    assert emitted == []


def test_device_change_says_when_it_takes_effect(qtbot):
    from PySide6.QtWidgets import QLabel

    texts = [w.text() for w in _tab(qtbot).findChildren(QLabel)]
    assert "Takes effect the next time fintrack starts." in texts
