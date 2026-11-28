"""Kinematics (spec #16): variable definitions evaluated on pose tracks. UI-free."""

from __future__ import annotations

from fintrack.core.kinematics.checker import CompiledRow, Symbol
from fintrack.core.kinematics.compiler import (
    CompiledSet,
    check_variable_set,
    compile_variable_set,
    load_variable_set,
    save_variable_set,
)
from fintrack.core.kinematics.language import FormulaError
from fintrack.core.kinematics.evaluate import evaluate, example_pose
from fintrack.core.kinematics.export import export_kinematics
from fintrack.core.kinematics.library import library
from fintrack.core.kinematics.pose_files import discover_pose_files, pose_file_fps, read_pose_file
from fintrack.core.kinematics.types import (
    KEYPOINT_NAMES,
    REFERENCE_FRAME_NAMES,
    Definition,
    Evaluation,
    GeometryItem,
    KinematicsError,
    KinematicsState,
    LibraryEntry,
    PoseFileEntry,
    PoseFileError,
    RowCheck,
    ValueType,
    VariableSet,
)

__all__ = [
    "KinematicsError", "PoseFileError", "ValueType", "REFERENCE_FRAME_NAMES", "KEYPOINT_NAMES", "Definition",
    "VariableSet", "RowCheck", "GeometryItem", "Evaluation", "PoseFileEntry", "KinematicsState", "LibraryEntry",
    "CompiledSet", "CompiledRow", "Symbol", "FormulaError", "compile_variable_set",
    "check_variable_set", "save_variable_set", "load_variable_set", "read_pose_file", "discover_pose_files",
    "pose_file_fps", "evaluate", "example_pose", "library", "export_kinematics",
]
