"""Acceptance tests for the public core interfaces fixed by ticket #2 (spec #1).

Every public core name is importable from ``fintrack.core`` with its final signature. Later tickets may add
names, trailing parameters with defaults and trailing fields with defaults, but never rename, remove or reorder
what is listed here, so the checks below compare the listed parameters/fields and only reject extra ones that
are required.

The shared value types (AdjustmentRecipe, FilterSettings, Pose.empty, CancelToken, JobStatus) are real in this
ticket, so their behaviour is pinned too.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import json

import numpy as np
import pytest

REQUIRED = object()  # marker: parameter/field without a default


class _Make:
    """An expected default that is a core object, built only inside the test (core may not exist yet)."""

    def __init__(self, type_name: str):
        self.type_name = type_name

    def resolve(self, core):
        return getattr(core, self.type_name)()


def _core():
    return importlib.import_module("fintrack.core")


def _resolve(expected, core):
    return [(name, d.resolve(core) if isinstance(d, _Make) else d) for name, d in expected]


def _param_key(p: inspect.Parameter) -> str:
    # Only the kind matters for variadic parameters, their names are free.
    if p.kind is inspect.Parameter.VAR_POSITIONAL:
        return "*"
    if p.kind is inspect.Parameter.VAR_KEYWORD:
        return "**"
    return p.name


def _listed_params(params: list[inspect.Parameter], n_listed: int) -> list[tuple[str, object]]:
    """The first n_listed parameters, plus any later one that callers would be forced to pass."""
    keep = params[:n_listed] + [
        p
        for p in params[n_listed:]
        if p.default is inspect.Parameter.empty
        and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    return [
        (_param_key(p), REQUIRED if p.default is inspect.Parameter.empty else p.default) for p in keep
    ]


# ---------------------------------------------------------------------------------------------------------------
# Every catalogue name is exported by fintrack.core
# ---------------------------------------------------------------------------------------------------------------

CORE_NAMES = [
    # shared types
    "KEYPOINTS", "TAIL_KEYPOINTS", "KEYPOINT_COLORS", "Pose", "PoseTrack", "AdjustmentRecipe", "ModelInfo",
    "QCFlag", "ScoreMaps", "Prediction", "CancelToken", "Progress", "ProgressCallback", "PROJECT_SCHEMA_VERSION",
    "FintrackError", "ProjectError", "VideoError", "ModelError", "ReadOnlyModelError", "JobBusyError",
    # video source
    "VideoSource", "open_video", "VIDEO_EXTENSIONS",
    # adjustment recipes
    "apply_recipe", "compute_background", "crop_offset",
    # project
    "VideoEntry", "Project",
    # labels and QC
    "read_collected_data", "write_collected_data", "check_labels",
    # model library, device, predictor
    "default_library_path", "ModelLibrary", "DeviceInfo", "select_device", "Predictor",
    # tail-chain search, filters
    "tail_chain_search", "FilterSettings", "FilterResult", "apply_filters",
    # demo run, auto-adjust, auto-select
    "DEMO_WINDOW", "demo_run", "auto_adjust", "auto_select",
    # jobs, annotation run
    "AnnotationSettings", "VideoResult", "annotate_videos", "JobStatus", "JobRunner",
    # fine-tuning
    "FineTuneSettings", "FineTuneResult", "fine_tune",
    "FineTuneCancelled", "FineTunePlan", "plan_fine_tune", "heldout_split", "mean_pixel_error", "PRESET_EPOCHS",
    "LEARNING_RATE", "FINAL_LEARNING_RATE", "SECONDS_PER_IMAGE", "FIXED_OVERHEAD_S", "SPLIT_SEED",
]


@pytest.mark.parametrize("name", CORE_NAMES)
def test_core_exports_public_name(name):
    assert hasattr(_core(), name)


# ---------------------------------------------------------------------------------------------------------------
# Function signatures (parameter names, order, defaults; annotations are not compared)
# ---------------------------------------------------------------------------------------------------------------

FUNCTION_SIGNATURES = {
    "open_video": [("path", REQUIRED), ("cache_size", 64)],
    "apply_recipe": [("frame", REQUIRED), ("recipe", REQUIRED), ("background", None)],
    "compute_background": [("video", REQUIRED), ("n_samples", 50)],
    "crop_offset": [("recipe", REQUIRED)],
    "read_collected_data": [("path", REQUIRED)],
    "write_collected_data": [("path", REQUIRED), ("poses", REQUIRED), ("scorer", "fintrack")],
    "check_labels": [("poses", REQUIRED), ("frame_size", REQUIRED)],
    "default_library_path": [],
    "select_device": [("preferred", None)],
    "tail_chain_search": [("scoremaps", REQUIRED), ("radius_segments", 1.75)],
    "apply_filters": [("track", REQUIRED), ("settings", REQUIRED)],
    "demo_run": [
        ("video", REQUIRED), ("frame_index", REQUIRED), ("recipe", REQUIRED), ("predictor", REQUIRED),
        ("filters", None), ("tail_chain", True), ("background", None),
    ],
    "auto_adjust": [
        ("video", REQUIRED), ("predictor", REQUIRED), ("n_frames", 5), ("seed", None), ("background", None),
    ],
    "auto_select": [
        ("videos", REQUIRED), ("recipes", REQUIRED), ("n_per_video", REQUIRED), ("predictor", None),
        ("min_spacing", 10), ("exclude", None), ("seed", None), ("backgrounds", None),
    ],
    "annotate_videos": [
        ("videos", REQUIRED), ("model", REQUIRED), ("output_dir", REQUIRED),
        ("settings", _Make("AnnotationSettings")), ("progress", None), ("cancel", None), ("device", None),
    ],
    "fine_tune": [
        ("project", REQUIRED), ("parent", REQUIRED), ("library", REQUIRED), ("settings", REQUIRED),
        ("progress", None), ("cancel", None), ("device", None),
    ],
    "heldout_split": [("keys", REQUIRED), ("test_fraction", REQUIRED), ("min_test_frames", REQUIRED), ("seed", 0)],
    "plan_fine_tune": [("project", REQUIRED), ("parent", REQUIRED), ("library", REQUIRED), ("settings", REQUIRED)],
    "mean_pixel_error": [("truth", REQUIRED), ("predicted", REQUIRED)],
}


@pytest.mark.parametrize("name", sorted(FUNCTION_SIGNATURES))
def test_core_function_has_catalogue_signature(name):
    core = _core()
    expected = _resolve(FUNCTION_SIGNATURES[name], core)
    params = list(inspect.signature(getattr(core, name)).parameters.values())
    assert _listed_params(params, len(expected)) == expected


# ---------------------------------------------------------------------------------------------------------------
# Constructor and method signatures of the non-dataclass classes
# ---------------------------------------------------------------------------------------------------------------

# (class, attribute, kind): kind "init" = calling the class, "method" = instance method (self dropped),
# "classmethod" = called on the class.
METHOD_SIGNATURES = {
    ("VideoSource", "__init__", "init"): [("path", REQUIRED), ("cache_size", 64)],
    ("VideoSource", "frame", "method"): [("index", REQUIRED)],
    ("VideoSource", "close", "method"): [],
    ("VideoSource", "__enter__", "method"): [],
    ("VideoSource", "__exit__", "method"): [("*", REQUIRED)],
    ("Project", "create", "classmethod"): [("folder", REQUIRED), ("name", None)],
    ("Project", "open", "classmethod"): [("folder", REQUIRED)],
    ("Project", "save", "method"): [],
    ("Project", "videos", "method"): [],
    ("Project", "add_videos", "method"): [("paths", REQUIRED)],
    ("Project", "remove_video", "method"): [("video_id", REQUIRED)],
    ("Project", "relink_video", "method"): [("video_id", REQUIRED), ("new_path", REQUIRED)],
    ("Project", "open_video", "method"): [("video_id", REQUIRED)],
    ("Project", "recipe", "method"): [("video_id", REQUIRED)],
    ("Project", "set_recipe", "method"): [("video_ids", REQUIRED), ("recipe", REQUIRED)],
    ("Project", "background", "method"): [("video_id", REQUIRED)],
    ("Project", "frame_selection", "method"): [("video_id", REQUIRED)],
    ("Project", "set_frame_selection", "method"): [("video_id", REQUIRED), ("frames", REQUIRED)],
    ("Project", "labels", "method"): [("video_id", REQUIRED)],
    ("Project", "save_labels", "method"): [("video_id", REQUIRED), ("labels", REQUIRED)],
    ("Project", "review_decisions", "method"): [],
    ("Project", "set_review_decision", "method"): [
        ("video_id", REQUIRED), ("frame", REQUIRED), ("decision", REQUIRED),
    ],
    ("Project", "run_history", "method"): [],
    ("Project", "add_run", "method"): [("record", REQUIRED)],
    ("ModelLibrary", "__init__", "init"): [("root", None)],
    ("ModelLibrary", "list", "method"): [],
    ("ModelLibrary", "get", "method"): [("name", REQUIRED)],
    ("ModelLibrary", "default", "method"): [],
    ("ModelLibrary", "set_default", "method"): [("name", REQUIRED)],
    ("ModelLibrary", "import_package", "method"): [("path", REQUIRED)],
    ("ModelLibrary", "export_package", "method"): [("name", REQUIRED), ("dest", REQUIRED)],
    ("ModelLibrary", "remove", "method"): [("name", REQUIRED)],
    ("ModelLibrary", "register", "method"): [("package_dir", REQUIRED)],
    ("ModelLibrary", "replay_set", "method"): [("name", REQUIRED)],
    ("Predictor", "__init__", "init"): [("model", REQUIRED), ("device", None)],
    ("FineTunePlan", "estimate_seconds", "method"): [("device", REQUIRED)],
    ("Predictor", "predict", "method"): [
        ("frames", REQUIRED), ("return_scoremaps", False), ("offset", (0.0, 0.0)),
    ],
    ("CancelToken", "cancel", "method"): [],
    ("JobRunner", "__init__", "init"): [],
    ("JobRunner", "submit", "method"): [("name", REQUIRED), ("fn", REQUIRED), ("*", REQUIRED), ("**", REQUIRED)],
    ("JobRunner", "cancel", "method"): [],
    ("JobRunner", "result", "method"): [],
    ("JobRunner", "wait", "method"): [("timeout", None)],
    ("AdjustmentRecipe", "to_dict", "method"): [],
    ("AdjustmentRecipe", "from_dict", "classmethod"): [("d", REQUIRED)],
    ("AdjustmentRecipe", "is_identity", "method"): [],
    ("FilterSettings", "to_dict", "method"): [],
    ("FilterSettings", "from_dict", "classmethod"): [("d", REQUIRED)],
    ("Pose", "empty", "classmethod"): [],
}


def _method_params(cls, attr: str, kind: str) -> list[inspect.Parameter]:
    if kind == "init":
        return list(inspect.signature(cls).parameters.values())
    params = list(inspect.signature(getattr(cls, attr)).parameters.values())
    return params[1:] if kind == "method" else params


@pytest.mark.parametrize(
    "cls_name, attr, kind",
    sorted(METHOD_SIGNATURES),
    ids=[f"{c}.{a}" for c, a, _ in sorted(METHOD_SIGNATURES)],
)
def test_core_method_has_catalogue_signature(cls_name, attr, kind):
    core = _core()
    expected = _resolve(METHOD_SIGNATURES[(cls_name, attr, kind)], core)
    params = _method_params(getattr(core, cls_name), attr, kind)
    assert _listed_params(params, len(expected)) == expected


PROPERTIES = [
    ("Pose", "visible"),
    ("CancelToken", "cancelled"),
    ("JobRunner", "status"),
    ("JobRunner", "progress"),
    ("FineTunePlan", "n_train"),
]


@pytest.mark.parametrize("cls_name, attr", PROPERTIES, ids=[f"{c}.{a}" for c, a in PROPERTIES])
def test_core_attribute_is_a_property(cls_name, attr):
    assert isinstance(inspect.getattr_static(getattr(_core(), cls_name), attr), property)


# ---------------------------------------------------------------------------------------------------------------
# Dataclasses: frozen, field names, order and defaults
# ---------------------------------------------------------------------------------------------------------------

DATACLASS_FIELDS = {
    "Pose": [("xy", REQUIRED), ("likelihood", None)],
    "PoseTrack": [("frames", REQUIRED), ("xy", REQUIRED), ("likelihood", REQUIRED)],
    "AdjustmentRecipe": [
        ("brightness", 0.0), ("contrast", 1.0), ("gamma", 1.0), ("clahe", 0.0), ("invert", False),
        ("motion_view", False), ("crop", None),
    ],
    "ModelInfo": [
        ("name", REQUIRED), ("path", REQUIRED), ("keypoints", REQUIRED), ("parent", None), ("created", ""),
        ("training_data", ""), ("settings", {}), ("heldout_error_px", None), ("is_base", False),
    ],
    "QCFlag": [("code", REQUIRED), ("keypoint", REQUIRED), ("message", REQUIRED)],
    "ScoreMaps": [("heatmaps", REQUIRED), ("stride", REQUIRED), ("locref", None), ("offset", (0.0, 0.0))],
    "Prediction": [("pose", REQUIRED), ("scoremaps", None)],
    "Progress": [("fraction", REQUIRED), ("message", ""), ("loss", None)],
    "FilterSettings": [
        ("likelihood_cutoff", None), ("cutoff_action", "flag"), ("max_speed", None), ("max_gap", 5),
    ],
    "FilterResult": [("track", REQUIRED), ("flags", REQUIRED)],
    "AnnotationSettings": [
        ("tail_chain", True), ("filters", _Make("FilterSettings")), ("labeled_video", False),
        ("quality_report", False),
    ],
    "VideoResult": [("video", REQUIRED), ("ok", REQUIRED), ("outputs", ()), ("error", None)],
    "FineTuneSettings": [
        ("name", REQUIRED), ("preset", "standard"), ("training_data", "replay"), ("test_fraction", 0.10),
        ("min_test_frames", 5), ("full_set_dir", None),
    ],
    "FineTunePlan": [
        ("n_approved", REQUIRED), ("n_test", REQUIRED), ("n_train_new", REQUIRED), ("n_extra", REQUIRED),
        ("epochs", REQUIRED), ("heldout", REQUIRED), ("train", REQUIRED),
    ],
    "FineTuneResult": [("model", REQUIRED), ("heldout_error_px", REQUIRED), ("parent_heldout_error_px", REQUIRED)],
    "VideoEntry": [("video_id", REQUIRED), ("path", REQUIRED), ("missing", REQUIRED)],
    "DeviceInfo": [("device", REQUIRED), ("description", REQUIRED)],
}


def _field_default(f: dataclasses.Field):
    if f.default is not dataclasses.MISSING:
        return f.default
    if f.default_factory is not dataclasses.MISSING:
        return f.default_factory()
    return REQUIRED


@pytest.mark.parametrize("name", sorted(DATACLASS_FIELDS))
def test_shared_type_has_catalogue_fields(name):
    core = _core()
    expected = _resolve(DATACLASS_FIELDS[name], core)
    fields = dataclasses.fields(getattr(core, name))
    listed = list(fields[: len(expected)]) + [f for f in fields[len(expected):] if _field_default(f) is REQUIRED]
    assert [(f.name, _field_default(f)) for f in listed] == expected


@pytest.mark.parametrize("name", sorted(DATACLASS_FIELDS))
def test_shared_type_is_frozen_dataclass(name):
    cls = getattr(_core(), name)
    assert dataclasses.is_dataclass(cls) and cls.__dataclass_params__.frozen


# ---------------------------------------------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------------------------------------------

EXCEPTION_PARENTS = [
    ("FintrackError", None),
    ("ProjectError", "FintrackError"),
    ("VideoError", "FintrackError"),
    ("ModelError", "FintrackError"),
    ("ReadOnlyModelError", "ModelError"),
    ("JobBusyError", "FintrackError"),
    ("FineTuneCancelled", "FintrackError"),
]


@pytest.mark.parametrize("name, parent", EXCEPTION_PARENTS, ids=[n for n, _ in EXCEPTION_PARENTS])
def test_error_type_subclasses_its_parent(name, parent):
    core = _core()
    parent_cls = Exception if parent is None else getattr(core, parent)
    assert issubclass(getattr(core, name), parent_cls)


# ---------------------------------------------------------------------------------------------------------------
# Constants, keypoints and colours (#1, user story 49; spec "Keypoints and convention")
# ---------------------------------------------------------------------------------------------------------------

EXPECTED_KEYPOINTS = (
    "eye_left", "eye_right", "swimbladder",
    "tail1", "tail2", "tail3", "tail4", "tail5", "tail6", "tail7", "tail8", "tail9",
)

# eye_left magenta, eye_right cyan, swim bladder yellow, tail green to red:
# tailk r = round(255*(k-1)/8), g = 255 - r, b = 0 (catalogue formula, evaluated by hand).
EXPECTED_COLORS = {
    "eye_left": (255, 0, 255),
    "eye_right": (0, 255, 255),
    "swimbladder": (255, 255, 0),
    "tail1": (0, 255, 0),
    "tail2": (32, 223, 0),
    "tail3": (64, 191, 0),
    "tail4": (96, 159, 0),
    "tail5": (128, 127, 0),
    "tail6": (159, 96, 0),
    "tail7": (191, 64, 0),
    "tail8": (223, 32, 0),
    "tail9": (255, 0, 0),
}


def test_keypoints_are_the_twelve_in_spec_order():
    assert _core().KEYPOINTS == EXPECTED_KEYPOINTS


def test_tail_keypoints_are_tail1_to_tail9():
    assert _core().TAIL_KEYPOINTS == EXPECTED_KEYPOINTS[3:]


def test_tail_keypoints_follow_head_keypoints():
    core = _core()
    assert core.TAIL_KEYPOINTS == core.KEYPOINTS[3:]


def test_keypoint_colors_cover_exactly_the_keypoints():
    assert set(_core().KEYPOINT_COLORS) == set(EXPECTED_KEYPOINTS)


@pytest.mark.parametrize("keypoint", EXPECTED_KEYPOINTS)
def test_keypoint_has_display_colour(keypoint):
    assert _core().KEYPOINT_COLORS[keypoint] == EXPECTED_COLORS[keypoint]


def test_project_schema_version_is_one():
    assert _core().PROJECT_SCHEMA_VERSION == 1


def test_fine_tune_presets_and_rates():
    core = _core()
    assert (core.PRESET_EPOCHS, core.LEARNING_RATE, core.FINAL_LEARNING_RATE, core.SPLIT_SEED) == (
        {
            "replay": {"quick": 3, "standard": 8, "thorough": 20},
            "full": {"quick": 1, "standard": 2, "thorough": 5},
            "none": {"quick": 30, "standard": 80, "thorough": 200},
        },
        1e-5, 1e-6, 0,
    )


def test_fine_tune_time_estimate_constants():
    core = _core()
    assert (core.SECONDS_PER_IMAGE, core.FIXED_OVERHEAD_S) == ({"cuda": 0.5, "cpu": 5.0}, 60.0)


def test_demo_window_is_fifteen_frames():
    assert _core().DEMO_WINDOW == 15


def test_video_extensions_cover_supported_formats():
    assert _core().VIDEO_EXTENSIONS == (".avi", ".mp4", ".mov", ".tif", ".tiff")


# ---------------------------------------------------------------------------------------------------------------
# Shared value types implemented in this ticket
# ---------------------------------------------------------------------------------------------------------------

def test_default_adjustment_recipe_is_identity():
    assert _core().AdjustmentRecipe().is_identity() is True


NON_IDENTITY_SETTINGS = {
    "brightness": 10.0,
    "contrast": 2.0,
    "gamma": 2.0,
    "clahe": 2.0,
    "invert": True,
    "motion_view": True,
    "crop": (0, 0, 10, 10),
}


@pytest.mark.parametrize("field_name", sorted(NON_IDENTITY_SETTINGS))
def test_adjustment_recipe_with_a_changed_setting_is_not_identity(field_name):
    recipe = _core().AdjustmentRecipe(**{field_name: NON_IDENTITY_SETTINGS[field_name]})
    assert recipe.is_identity() is False


ROUND_TRIP_RECIPES = {
    "default": {},
    "crop_only": {"crop": (1, 2, 3, 4)},
    "all_set": {
        "brightness": -20.0, "contrast": 2.5, "gamma": 0.5, "clahe": 3.0, "invert": True, "motion_view": True,
        "crop": (1, 2, 3, 4),
    },
}


@pytest.mark.parametrize("case", sorted(ROUND_TRIP_RECIPES))
def test_adjustment_recipe_round_trips_through_dict(case):
    AdjustmentRecipe = _core().AdjustmentRecipe
    recipe = AdjustmentRecipe(**ROUND_TRIP_RECIPES[case])
    assert AdjustmentRecipe.from_dict(recipe.to_dict()) == recipe


@pytest.mark.parametrize("case", sorted(ROUND_TRIP_RECIPES))
def test_adjustment_recipe_round_trips_through_json(case):
    # Recipes are stored in the project's JSON (#1, user story 25): crop must come back as a tuple.
    AdjustmentRecipe = _core().AdjustmentRecipe
    recipe = AdjustmentRecipe(**ROUND_TRIP_RECIPES[case])
    assert AdjustmentRecipe.from_dict(json.loads(json.dumps(recipe.to_dict()))) == recipe


ROUND_TRIP_FILTERS = {
    "default": {},
    "all_set": {"likelihood_cutoff": 0.6, "cutoff_action": "remove", "max_speed": 20.0, "max_gap": 3},
}


@pytest.mark.parametrize("case", sorted(ROUND_TRIP_FILTERS))
def test_filter_settings_round_trip_through_dict(case):
    FilterSettings = _core().FilterSettings
    settings = FilterSettings(**ROUND_TRIP_FILTERS[case])
    assert FilterSettings.from_dict(settings.to_dict()) == settings


@pytest.mark.parametrize("case", sorted(ROUND_TRIP_FILTERS))
def test_filter_settings_round_trip_through_json(case):
    FilterSettings = _core().FilterSettings
    settings = FilterSettings(**ROUND_TRIP_FILTERS[case])
    assert FilterSettings.from_dict(json.loads(json.dumps(settings.to_dict()))) == settings


def test_empty_pose_has_one_point_per_keypoint():
    assert _core().Pose.empty().xy.shape == (12, 2)


def test_empty_pose_is_all_nan():
    assert np.isnan(_core().Pose.empty().xy).all()


def test_empty_pose_has_no_likelihood():
    assert _core().Pose.empty().likelihood is None


def test_empty_pose_has_no_visible_keypoint():
    assert np.array_equal(_core().Pose.empty().visible, np.zeros(12, dtype=bool))


def test_cancel_token_starts_not_cancelled():
    assert _core().CancelToken().cancelled is False


def test_cancel_token_is_cancelled_after_cancel():
    token = _core().CancelToken()
    token.cancel()
    assert token.cancelled is True


JOB_STATUS_VALUES = {
    "IDLE": "idle",
    "RUNNING": "running",
    "DONE": "done",
    "FAILED": "failed",
    "CANCELLED": "cancelled",
}


@pytest.mark.parametrize("member", list(JOB_STATUS_VALUES))
def test_job_status_member_has_value(member):
    assert _core().JobStatus[member].value == JOB_STATUS_VALUES[member]


def test_job_status_is_a_string_enum():
    assert issubclass(_core().JobStatus, str)
