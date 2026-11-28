"""Acceptance tests for the Models tab and device display (#5, #1 user stories 7-13)."""

from __future__ import annotations

import os
import stat
import zipfile
from pathlib import Path

import pytest

from fintrack.core import BASE_MODEL_NAME, DeviceInfo, ModelLibrary, write_model_package
from fintrack.ui import MainWindow
from fintrack.ui.models_tab import ModelsTab

HEADERS = ["Name", "Parent", "Created", "Training data", "Held-out error (px)", "Default", "Base"]
COL_NAME, COL_DEFAULT = 0, 5
STAR = "\u2605"


@pytest.fixture(autouse=True)
def _clear_read_only(tmp_path):
    # Base packages are imported read-only; let pytest delete them afterwards (Windows refuses read-only files).
    yield
    for dirpath, dirnames, filenames in os.walk(tmp_path):
        for entry in dirnames + filenames:
            try:
                os.chmod(os.path.join(dirpath, entry), stat.S_IWRITE | stat.S_IREAD)
            except OSError:
                pass


def _package(tmp_path: Path, name: str, **kwargs) -> Path:
    src = tmp_path / f"src_{name}"
    src.mkdir(parents=True, exist_ok=True)
    weights = src / "weights.bin"
    config = src / "config.txt"
    weights.write_bytes(b"weights-bytes")
    config.write_bytes(b"method: dummy\n")
    dest = tmp_path / "pkgs" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_model_package(dest, name=name, weights=weights, config=config, **kwargs)
    return dest


def _library(tmp_path: Path, *names: str) -> ModelLibrary:
    lib = ModelLibrary(tmp_path / "lib")
    for name in names:
        lib.import_package(_package(tmp_path, name, is_base=(name == BASE_MODEL_NAME)))
    return lib


def _make_tab(qtbot, library):
    # Built inside each test (not a fixture) so a stub failure is reported as a test failure.
    tab = ModelsTab(library)
    qtbot.addWidget(tab)
    return tab


def _row_names(tab):
    return [tab.table.item(r, COL_NAME).text() for r in range(tab.table.rowCount())]


def test_table_lists_models_with_columns(qtbot, tmp_path):
    tab = _make_tab(qtbot, _library(tmp_path, "m1", "m2"))
    assert tab.table.rowCount() == 2


def test_table_lists_models_with_columns_header_labels(qtbot, tmp_path):
    tab = _make_tab(qtbot, _library(tmp_path, "m1", "m2"))
    labels = [tab.table.horizontalHeaderItem(c).text() for c in range(tab.table.columnCount())]
    assert labels == HEADERS


def test_table_rows_show_model_names(qtbot, tmp_path):
    tab = _make_tab(qtbot, _library(tmp_path, "m1", "m2"))
    assert sorted(_row_names(tab)) == ["m1", "m2"]


def test_import_path_adds_row_and_emits(qtbot, tmp_path):
    tab = _make_tab(qtbot, _library(tmp_path, "m1"))
    tab.import_path(_package(tmp_path, "m2"))
    assert sorted(_row_names(tab)) == ["m1", "m2"]


def test_import_path_returns_true(qtbot, tmp_path):
    tab = _make_tab(qtbot, _library(tmp_path))
    assert tab.import_path(_package(tmp_path, "m2")) is True


def test_import_path_adds_row_and_emits_signal(qtbot, tmp_path):
    tab = _make_tab(qtbot, _library(tmp_path))
    pkg = _package(tmp_path, "m2")
    with qtbot.waitSignal(tab.modelsChanged, timeout=1000):
        tab.import_path(pkg)


def test_import_error_returns_false(qtbot, tmp_path):
    tab = _make_tab(qtbot, _library(tmp_path))
    assert tab.import_path(tmp_path / "no_such_package") is False


def test_import_error_shown_in_message_label(qtbot, tmp_path):
    tab = _make_tab(qtbot, _library(tmp_path))
    tab.import_path(tmp_path / "no_such_package")
    assert tab.message_label.text() != ""


def test_import_existing_name_leaves_table_unchanged(qtbot, tmp_path):
    tab = _make_tab(qtbot, _library(tmp_path, "m1"))
    tab.import_path(tmp_path / "pkgs" / "m1")
    assert _row_names(tab) == ["m1"]


def test_remove_button_disabled_for_base(qtbot, tmp_path):
    tab = _make_tab(qtbot, _library(tmp_path, BASE_MODEL_NAME, "m1"))
    tab.select(BASE_MODEL_NAME)
    assert tab.remove_button.isEnabled() is False


def test_remove_button_enabled_for_fine_tuned(qtbot, tmp_path):
    tab = _make_tab(qtbot, _library(tmp_path, BASE_MODEL_NAME, "m1"))
    tab.select("m1")
    assert tab.remove_button.isEnabled() is True


def test_remove_selected_removes_row(qtbot, tmp_path):
    tab = _make_tab(qtbot, _library(tmp_path, "m1", "m2"))
    tab.select("m1")
    tab.remove_selected()
    assert _row_names(tab) == ["m2"]


def test_set_default_marks_row(qtbot, tmp_path):
    tab = _make_tab(qtbot, _library(tmp_path, "m1", "m2"))
    tab.select("m2")
    tab.set_selected_default()
    row = _row_names(tab).index("m2")
    assert tab.table.item(row, COL_DEFAULT).text() == STAR


def test_set_default_marks_row_only_that_row(qtbot, tmp_path):
    tab = _make_tab(qtbot, _library(tmp_path, "m1", "m2"))
    tab.select("m2")
    tab.set_selected_default()
    marks = [tab.table.item(r, COL_DEFAULT).text() for r in range(tab.table.rowCount())]
    assert marks.count(STAR) == 1


def test_set_default_is_stored_in_library(qtbot, tmp_path):
    lib = _library(tmp_path, "m1", "m2")
    tab = _make_tab(qtbot, lib)
    tab.select("m2")
    tab.set_selected_default()
    assert lib.default().name == "m2"


def test_export_selected_returns_existing_file(qtbot, tmp_path):
    tab = _make_tab(qtbot, _library(tmp_path, "m1"))
    tab.select("m1")
    out = tmp_path / "out"
    out.mkdir()
    result = tab.export_selected(out)
    assert result is not None and Path(result).is_file()


def test_export_selected_writes_zip(qtbot, tmp_path):
    tab = _make_tab(qtbot, _library(tmp_path, "m1"))
    tab.select("m1")
    out = tmp_path / "out"
    out.mkdir()
    result = tab.export_selected(out)
    assert result is not None and zipfile.is_zipfile(result)


def test_main_window_shows_device(qtbot):
    window = MainWindow(device=DeviceInfo("cpu", "CPU"))
    qtbot.addWidget(window)
    assert window.device_label.text() == "Device: CPU"


def test_main_window_device_not_checked_by_default(qtbot):
    window = MainWindow(library=None)
    qtbot.addWidget(window)
    assert window.device_label.text() == "Device: not checked"


def test_main_window_with_library_has_models_tab(qtbot, tmp_path):
    window = MainWindow(library=_library(tmp_path, "m1"))
    qtbot.addWidget(window)
    assert isinstance(window.models_tab, ModelsTab)


def test_main_window_with_library_keeps_tab_titles(qtbot, tmp_path):
    window = MainWindow(library=_library(tmp_path, "m1"))
    qtbot.addWidget(window)
    tabs = window.tabs
    assert [tabs.tabText(i) for i in range(tabs.count())] == ["Annotate", "Fine-tune", "Models", "Settings", "Kinematics"]
