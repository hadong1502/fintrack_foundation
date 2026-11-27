"""The Kinematics tab (spec #16)."""

from __future__ import annotations

from fintrack.ui.kinematics.files_panel import PoseFilesPanel
from fintrack.ui.kinematics.preview import PreviewEvaluator
from fintrack.ui.kinematics.tab import KinematicsTab
from fintrack.ui.kinematics.trace_plot import TracePlot
from fintrack.ui.kinematics.variable_table import VariableTable

__all__ = ["KinematicsTab", "PoseFilesPanel", "PreviewEvaluator", "TracePlot", "VariableTable"]
