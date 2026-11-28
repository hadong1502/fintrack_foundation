"""fintrack core: all logic, UI-free.

Every public name is re-exported here; import from `fintrack.core`, not from its private modules. This package
imports neither Qt nor torch/DeepLabCut (those are imported lazily inside the functions that need them).
"""

from __future__ import annotations

from fintrack.core.annotate import (
    GAP_FILLED_LIKELIHOOD,
    AnnotationSettings,
    VideoResult,
    annotate_videos,
    output_paths,
    run_annotation,
    split_progress,
)
from fintrack.core.annotate_outputs import pose_table
from fintrack.core.autoadjust import auto_adjust
from fintrack.core.autoselect import auto_select
from fintrack.core.demo import DEMO_WINDOW, demo_frames, demo_result, demo_run
from fintrack.core.device import DeviceInfo, select_device
from fintrack.core.errors import (
    FineTuneCancelled,
    FintrackError,
    JobBusyError,
    ModelError,
    ProjectError,
    ProjectLockedError,
    ReadOnlyModelError,
    VideoError,
)
from fintrack.core.filters import (
    DEFAULT_FILTERS,
    DEFAULT_MAX_SPEED,
    SPEED_REANCHOR,
    FilterResult,
    FilterSettings,
    apply_filters,
)
from fintrack.core.finetune import (
    FINAL_LEARNING_RATE,
    FIXED_OVERHEAD_S,
    LEARNING_RATE,
    PRESET_EPOCHS,
    SECONDS_PER_IMAGE,
    SPLIT_SEED,
    FineTunePlan,
    FineTuneResult,
    FineTuneSettings,
    fine_tune,
    heldout_split,
    mean_pixel_error,
    plan_fine_tune,
)
from fintrack.core.jobs import JobRunner, JobStatus
from fintrack.core.keypoints import KEYPOINT_COLORS, KEYPOINTS, SKELETON, TAIL_KEYPOINTS
from fintrack.core.kinematics import (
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
    check_variable_set,
    discover_pose_files,
    evaluate,
    example_pose,
    export_kinematics,
    library,
    load_variable_set,
    pose_file_fps,
    read_pose_file,
    save_variable_set,
)
from fintrack.core.labels import (
    COLLECTED_DATA,
    TAIL_LENGTH_RANGE,
    TAIL_SPACING_RANGE,
    check_labels,
    eye_sides_swapped,
    frame_from_image_name,
    image_name,
    read_collected_data,
    write_collected_data,
)
from fintrack.core.models import (
    BASE_MODEL_NAME,
    MODEL_FORMAT_VERSION,
    MODEL_MANIFEST,
    ModelLibrary,
    default_library_path,
    read_model_info,
    write_model_package,
)
from fintrack.core.predictor import Predictor, batch_size_for
from fintrack.core.project import PROJECT_FILE, PROJECT_SCHEMA_VERSION, Project, VideoEntry
from fintrack.core.recipe import AdjustmentRecipe, apply_recipe, compute_background, crop_offset
from fintrack.core.settings import AppSettings, load_settings, save_settings, settings_path
from fintrack.core.tailchain import (
    MIN_RADIUS_CELLS,
    SEGMENT_PER_HEAD,
    TAIL1_RADIUS_FACTOR,
    global_decode,
    tail_chain_search,
)
from fintrack.core.types import (
    CancelToken,
    ModelInfo,
    Pose,
    PoseTrack,
    Prediction,
    Progress,
    ProgressCallback,
    QCFlag,
    ScoreMaps,
)
from fintrack.core.video import VIDEO_EXTENSIONS, VideoSource, open_video

__all__ = [
    # shared types
    "KEYPOINTS", "TAIL_KEYPOINTS", "KEYPOINT_COLORS", "SKELETON", "Pose", "PoseTrack", "AdjustmentRecipe", "ModelInfo",
    "QCFlag", "ScoreMaps", "Prediction", "CancelToken", "Progress", "ProgressCallback", "PROJECT_SCHEMA_VERSION",
    "FintrackError", "FineTuneCancelled", "ProjectError", "ProjectLockedError", "VideoError", "ModelError", "ReadOnlyModelError", "JobBusyError",
    # video source
    "VideoSource", "open_video", "VIDEO_EXTENSIONS",
    # adjustment recipes
    "apply_recipe", "compute_background", "crop_offset",
    # project
    "VideoEntry", "Project", "PROJECT_FILE",
    # labels and QC
    "read_collected_data", "write_collected_data", "check_labels", "COLLECTED_DATA", "TAIL_LENGTH_RANGE",
    "TAIL_SPACING_RANGE", "eye_sides_swapped", "image_name", "frame_from_image_name",
    # model library, device, predictor
    "default_library_path", "ModelLibrary", "MODEL_MANIFEST", "MODEL_FORMAT_VERSION", "BASE_MODEL_NAME",
    "write_model_package", "read_model_info", "DeviceInfo", "select_device", "Predictor", "batch_size_for",
    # tail-chain search, filters
    "tail_chain_search", "global_decode", "SEGMENT_PER_HEAD", "TAIL1_RADIUS_FACTOR", "MIN_RADIUS_CELLS",
    "FilterSettings", "FilterResult", "apply_filters",
    "DEFAULT_FILTERS", "DEFAULT_MAX_SPEED", "SPEED_REANCHOR",
    # demo run, auto-adjust, auto-select
    "DEMO_WINDOW", "demo_frames", "demo_run", "demo_result", "auto_adjust", "auto_select",
    # jobs, annotation run
    "AnnotationSettings", "VideoResult", "annotate_videos", "run_annotation", "split_progress", "output_paths",
    "GAP_FILLED_LIKELIHOOD", "pose_table", "JobStatus", "JobRunner",
    # fine-tuning
    "FineTuneSettings", "FineTuneResult", "fine_tune", "FineTunePlan", "plan_fine_tune", "heldout_split",
    "mean_pixel_error", "PRESET_EPOCHS", "LEARNING_RATE", "FINAL_LEARNING_RATE", "SECONDS_PER_IMAGE",
    "FIXED_OVERHEAD_S", "SPLIT_SEED",
    # kinematics (spec #16)
    "KinematicsError", "PoseFileError", "ValueType", "REFERENCE_FRAME_NAMES", "KEYPOINT_NAMES", "Definition",
    "VariableSet", "RowCheck", "GeometryItem", "Evaluation", "PoseFileEntry", "KinematicsState", "LibraryEntry",
    "check_variable_set", "save_variable_set", "load_variable_set", "read_pose_file", "discover_pose_files",
    "pose_file_fps", "evaluate", "example_pose", "library", "export_kinematics",
    # settings
    "AppSettings", "settings_path", "load_settings", "save_settings",
]
