"""Filter panel on the Annotate tab (ticket #7)."""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QSpinBox,
    QWidget,
)

from fintrack.core import DEFAULT_MAX_SPEED, DEMO_WINDOW, AnnotationSettings, FilterSettings, Project
from fintrack.ui.status import SAVE_ERRORS, show_status

DEFAULT_CUTOFF = 0.6


class FilterPanel(QWidget):
    """Tail-chain search, likelihood cut-off, speed limit and gap fill; every change is saved in the project."""

    settingsChanged = Signal(object)  # emits AnnotationSettings

    def __init__(self, project: Project, parent=None):
        super().__init__(parent)
        self.project = project
        s = project.annotation_settings()
        f = s.filters

        self.tail_chain_box = QCheckBox("Tail-chain search", self)
        self.tail_chain_box.setChecked(s.tail_chain)

        self.cutoff_box = QCheckBox("Likelihood cut-off", self)
        self.cutoff_box.setChecked(f.likelihood_cutoff is not None)
        self.cutoff_spin = QDoubleSpinBox(self)
        self.cutoff_spin.setRange(0.0, 1.0)
        self.cutoff_spin.setSingleStep(0.05)
        self.cutoff_spin.setDecimals(2)
        self.cutoff_spin.setValue(DEFAULT_CUTOFF if f.likelihood_cutoff is None else f.likelihood_cutoff)
        self.action_box = QComboBox(self)
        self.action_box.addItem("Flag", "flag")
        self.action_box.addItem("Remove", "remove")
        self.action_box.setCurrentIndex(1 if f.cutoff_action == "remove" else 0)

        self.speed_box = QCheckBox("Speed limit", self)
        self.speed_box.setChecked(f.max_speed is not None)
        self.speed_spin = QDoubleSpinBox(self)
        self.speed_spin.setRange(1.0, 10000.0)
        self.speed_spin.setSuffix(" px/frame")
        self.speed_spin.setValue(DEFAULT_MAX_SPEED if f.max_speed is None else f.max_speed)

        self.gap_spin = QSpinBox(self)
        self.gap_spin.setRange(0, DEMO_WINDOW)
        self.gap_spin.setSuffix(" frames")
        self.gap_spin.setValue(f.max_gap)

        layout = QFormLayout(self)
        layout.addRow(self.tail_chain_box)
        layout.addRow(self.cutoff_box)
        layout.addRow("Cut-off", self.cutoff_spin)
        layout.addRow("Below cut-off", self.action_box)
        layout.addRow(self.speed_box)
        layout.addRow("Max speed", self.speed_spin)
        layout.addRow("Fill gaps up to", self.gap_spin)

        for spin in (self.cutoff_spin, self.speed_spin, self.gap_spin):
            spin.setKeyboardTracking(False)  # typing commits on Enter or focus loss, not on every key
        self._sync_enabled()
        for box in (self.tail_chain_box, self.cutoff_box, self.speed_box):
            box.toggled.connect(self._changed)
        for spin in (self.cutoff_spin, self.speed_spin, self.gap_spin):
            spin.valueChanged.connect(self._changed)
        self.action_box.currentIndexChanged.connect(self._changed)

    def _sync_enabled(self) -> None:
        on = self.cutoff_box.isChecked()
        self.cutoff_spin.setEnabled(on)
        self.action_box.setEnabled(on)
        self.speed_spin.setEnabled(self.speed_box.isChecked())
        self.gap_spin.setEnabled(self.speed_box.isChecked())  # gap fill only runs with a speed limit

    def settings(self) -> AnnotationSettings:
        current = self.project.annotation_settings()
        filters = FilterSettings(
            likelihood_cutoff=self.cutoff_spin.value() if self.cutoff_box.isChecked() else None,
            cutoff_action=self.action_box.currentData(),
            max_speed=self.speed_spin.value() if self.speed_box.isChecked() else None,
            max_gap=self.gap_spin.value(),
        )
        return replace(current, tail_chain=self.tail_chain_box.isChecked(), filters=filters)

    def _changed(self, *_args) -> None:
        self._sync_enabled()
        settings = self.settings()
        try:
            self.project.set_annotation_settings(settings)
        except SAVE_ERRORS as exc:  # shown; the demo still uses the new settings
            show_status(self, f"Could not save the annotation settings: {exc}")
        self.settingsChanged.emit(settings)
