"""The Settings tab: device, full base training set folder, default filters."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from fintrack.core import (
    DEFAULT_MAX_SPEED,
    DEMO_WINDOW,
    AnnotationSettings,
    AppSettings,
    FilterSettings,
    load_settings,
    save_settings,
)
from fintrack.core.filters import validate_filters
from fintrack.core.finetune_data import default_full_set_dir, full_set_status
from fintrack.ui.filter_panel import DEFAULT_CUTOFF

_DEVICES = (("Automatic (GPU if available)", "auto"), ("GPU", "cuda"), ("CPU", "cpu"))


class SettingsTab(QWidget):
    """Edits the per-user settings; nothing is stored until Save is pressed."""

    settingsSaved = Signal(object)  # emits AppSettings

    def __init__(self, library=None, parent=None):
        super().__init__(parent)
        self.library = library
        self.choose_folder = self._choose_folder  # replaceable in tests

        self.device_combo = QComboBox(self)
        for text, data in _DEVICES:
            self.device_combo.addItem(text, data)
        device_note = QLabel("Takes effect the next time fintrack starts.", self)

        self.full_set_edit = QLineEdit(self)
        self.full_set_edit.setPlaceholderText("Folder of the full base training set (DeepLabCut project)")
        self.browse_button = QPushButton("Browse...", self)
        self.full_set_status_label = QLabel(self)
        self.full_set_status_label.setWordWrap(True)

        self.tail_chain_box = QCheckBox("Tail-chain search", self)
        self.cutoff_box = QCheckBox("Likelihood cut-off", self)
        self.cutoff_spin = QDoubleSpinBox(self)
        self.cutoff_spin.setRange(0.0, 1.0)
        self.cutoff_spin.setSingleStep(0.05)
        self.cutoff_spin.setDecimals(2)
        self.action_box = QComboBox(self)
        self.action_box.addItem("Flag", "flag")
        self.action_box.addItem("Remove", "remove")
        self.speed_box = QCheckBox("Speed limit", self)
        self.speed_spin = QDoubleSpinBox(self)
        self.speed_spin.setRange(1.0, 10000.0)
        self.speed_spin.setSuffix(" px/frame")
        self.gap_spin = QSpinBox(self)
        self.gap_spin.setRange(0, DEMO_WINDOW)
        self.gap_spin.setSuffix(" frames")

        self.save_button = QPushButton("Save", self)
        self.restore_button = QPushButton("Restore defaults", self)
        self.status_label = QLabel(self)
        self.status_label.setWordWrap(True)

        device_group = QGroupBox("Compute device", self)
        form = QFormLayout(device_group)
        form.addRow("Device", self.device_combo)
        form.addRow(device_note)

        folder_group = QGroupBox("Full base training set", self)
        folder_box = QVBoxLayout(folder_group)
        row = QHBoxLayout()
        row.addWidget(self.full_set_edit, 1)
        row.addWidget(self.browse_button)
        folder_box.addLayout(row)
        folder_box.addWidget(self.full_set_status_label)

        filter_group = QGroupBox("Default filters for new projects", self)
        filters = QFormLayout(filter_group)
        filters.addRow(self.tail_chain_box)
        filters.addRow(self.cutoff_box)
        filters.addRow("Cut-off", self.cutoff_spin)
        filters.addRow("Below cut-off", self.action_box)
        filters.addRow(self.speed_box)
        filters.addRow("Max speed", self.speed_spin)
        filters.addRow("Fill gaps up to", self.gap_spin)

        buttons = QHBoxLayout()
        buttons.addWidget(self.save_button)
        buttons.addWidget(self.restore_button)
        buttons.addStretch(1)

        layout = QVBoxLayout(self)
        layout.addWidget(device_group)
        layout.addWidget(folder_group)
        layout.addWidget(filter_group)
        layout.addLayout(buttons)
        layout.addWidget(self.status_label)
        layout.addStretch(1)

        self._show(load_settings())

        self.full_set_edit.textChanged.connect(self._update_folder_status)
        self.browse_button.clicked.connect(self._browse)
        self.cutoff_box.toggled.connect(self._sync_enabled)
        self.speed_box.toggled.connect(self._sync_enabled)
        self.save_button.clicked.connect(self._save)
        self.restore_button.clicked.connect(lambda *_: self._show(AppSettings()))

    # --- widgets <-> settings

    def _show(self, s: AppSettings) -> None:
        i = self.device_combo.findData(s.device)
        self.device_combo.setCurrentIndex(i if i >= 0 else 0)
        self.full_set_edit.setText(s.full_set_dir or "")
        a, f = s.default_annotation, s.default_annotation.filters
        self.tail_chain_box.setChecked(a.tail_chain)
        self.cutoff_box.setChecked(f.likelihood_cutoff is not None)
        self.cutoff_spin.setValue(DEFAULT_CUTOFF if f.likelihood_cutoff is None else f.likelihood_cutoff)
        self.action_box.setCurrentIndex(max(0, self.action_box.findData(f.cutoff_action)))
        self.speed_box.setChecked(f.max_speed is not None)
        self.speed_spin.setValue(DEFAULT_MAX_SPEED if f.max_speed is None else f.max_speed)
        self.gap_spin.setValue(f.max_gap)
        self._sync_enabled()
        self._update_folder_status()

    def _sync_enabled(self, *_args) -> None:
        on = self.cutoff_box.isChecked()
        self.cutoff_spin.setEnabled(on)
        self.action_box.setEnabled(on)
        self.speed_spin.setEnabled(self.speed_box.isChecked())
        self.gap_spin.setEnabled(self.speed_box.isChecked())

    def _collect(self) -> AppSettings:
        device = self.device_combo.currentData()
        if device not in ("auto", "cpu", "cuda") and not (isinstance(device, str) and device.startswith("cuda:")):
            raise ValueError(f"Unknown device {device!r}.")
        filters = FilterSettings(
            likelihood_cutoff=self.cutoff_spin.value() if self.cutoff_box.isChecked() else None,
            cutoff_action=self.action_box.currentData(),
            max_speed=self.speed_spin.value() if self.speed_box.isChecked() else None,
            max_gap=self.gap_spin.value(),
        )
        validate_filters(filters)
        folder = self.full_set_edit.text().strip()
        return AppSettings(
            device=device,
            full_set_dir=folder or None,
            default_annotation=AnnotationSettings(tail_chain=self.tail_chain_box.isChecked(), filters=filters),
        )

    # --- actions

    def _update_folder_status(self, *_args) -> None:
        text = self.full_set_edit.text().strip()
        if text:
            path, reason = full_set_status(text)
            self.full_set_status_label.setText(f"Found: {path}" if path is not None else f"Not usable: {reason}")
            return
        if self.library is None:
            self.full_set_status_label.setText("No folder set.")
            return
        try:
            path, reason = full_set_status(default_full_set_dir(self.library))
        except Exception as exc:  # the base model may be missing; the label only informs
            path, reason = None, str(exc)
        self.full_set_status_label.setText(
            f"No folder set; the base model's own project is used. Found: {path}" if path is not None
            else f"No folder set; the base model's own project is not usable: {reason}"
        )

    def _choose_folder(self) -> str | None:
        folder = QFileDialog.getExistingDirectory(self, "Full base training set folder", self.full_set_edit.text())
        return folder or None

    def _browse(self, *_args) -> None:
        folder = self.choose_folder()
        if folder:
            self.full_set_edit.setText(str(folder))

    def _save(self, *_args) -> None:
        try:
            settings = self._collect()
            save_settings(settings)
        except (ValueError, OSError) as exc:
            self.status_label.setText(f"Not saved: {exc}")
            return
        self.status_label.setText("Saved.")
        self.settingsSaved.emit(settings)
