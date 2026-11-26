"""Acceptance tests for the annotation run (#1 ticket #12, task 2): DeepLabCut-format pose files, progress, cancel."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fakes import FakePredictor
from synthetic import write_avi

import fintrack
import fintrack.core.annotate as annotate_mod
from fintrack.core import (
    KEYPOINTS,
    AdjustmentRecipe,
    AnnotationSettings,
    CancelToken,
    FilterSettings,
    ModelInfo,
    Progress,
    Project,
    annotate_videos,
    batch_size_for,
    output_paths,
    run_annotation,
    split_progress,
)

SCORER = "fintrack_m1"
# Filters all off: no cut-off, no speed limit, no gap fill (default max_gap is 5, so it is set to 0 explicitly).
FILTERS_OFF = FilterSettings(likelihood_cutoff=None, max_speed=None, max_gap=0)


@pytest.fixture
def model(tmp_path):
    return ModelInfo(name="m1", path=tmp_path, keypoints=KEYPOINTS)


def _run(tmp_path, model, names=("v.avi",), recipe=None, settings=None, **kwargs):
    recipe = recipe or AdjustmentRecipe()
    paths = [write_avi(tmp_path / "in" / n, n=20, size=(64, 48), fps=30.0) for n in names]
    out = tmp_path / "out"
    kwargs.setdefault("predictor", FakePredictor())
    results = annotate_videos([(p, recipe) for p in paths], model, out, settings or AnnotationSettings(), **kwargs)
    return paths, out, results


@pytest.mark.parametrize(
    "fraction, n, expected",
    [(0.5, 4, (2, 0.0)), (0.625, 4, (2, 0.5)), (1.0, 4, (3, 1.0)), (0.0, 1, (0, 0.0))],
)
def test_split_progress(fraction, n, expected):
    assert split_progress(fraction, n) == pytest.approx(expected)


@pytest.mark.parametrize("hw, expected", [((960, 1280), 1), ((300, 300), 14), ((48, 64), 16), ((5000, 5000), 1)])
def test_batch_size_for(hw, expected):
    assert batch_size_for(*hw) == expected


def test_output_paths_names():
    got = output_paths(["a/v.avi"], "out")[0]
    out = Path("out")
    assert got == {
        "h5": out / "v_fintrack.h5",
        "csv": out / "v_fintrack.csv",
        "json": out / "v_fintrack.json",
        "labeled": out / "v_fintrack_labeled.mp4",
        "quality": out / "v_fintrack_quality.html",
        "flags": out / "v_fintrack_flags.csv",  # round 2 R2-1: output_paths gains key "flags"
    }


def test_duplicate_stems_get_distinct_outputs(tmp_path, model):
    a = write_avi(tmp_path / "a" / "v.avi")
    b = write_avi(tmp_path / "b" / "v.avi")
    out = tmp_path / "out"
    assert output_paths([a, b], out)[1]["h5"] == out / "v_2_fintrack.h5"


def test_duplicate_stems_run_writes_both(tmp_path, model):
    a = write_avi(tmp_path / "a" / "v.avi")
    b = write_avi(tmp_path / "b" / "v.avi")
    out = tmp_path / "out"
    annotate_videos([(a, AdjustmentRecipe()), (b, AdjustmentRecipe())], model, out, predictor=FakePredictor())
    assert sorted(p.name for p in out.glob("*.h5")) == ["v_2_fintrack.h5", "v_fintrack.h5"]


def _h5(out, stem="v"):
    return pd.read_hdf(out / f"{stem}_fintrack.h5", "df_with_missing")


def test_h5_layout(tmp_path, model):
    _, out, _ = _run(tmp_path, model)
    df = _h5(out)
    assert (list(df.columns.names), list(dict.fromkeys(df.columns.get_level_values(1))), list(df.index)) == (
        ["scorer", "bodyparts", "coords"],
        list(KEYPOINTS),
        list(range(20)),
    )


def test_h5_coords_level_is_x_y_likelihood(tmp_path, model):
    _, out, _ = _run(tmp_path, model)
    assert list(dict.fromkeys(_h5(out).columns.get_level_values(2))) == ["x", "y", "likelihood"]


def test_h5_values_at_frame_7(tmp_path, model):
    # Frame 7 is grey 70, height 48: FakePredictor puts eye_left at (70, 48) with likelihood 0.5.
    _, out, _ = _run(tmp_path, model)
    row = _h5(out).loc[7]
    got = (row[(SCORER, "eye_left", "x")], row[(SCORER, "eye_left", "y")], row[(SCORER, "eye_left", "likelihood")])
    assert got == (70.0, 48.0, 0.5)


def test_csv_equals_h5_values(tmp_path, model):
    _, out, _ = _run(tmp_path, model)
    csv = pd.read_csv(out / "v_fintrack.csv", header=[0, 1, 2], index_col=0)
    np.testing.assert_allclose(csv.to_numpy(float), _h5(out).to_numpy(float))


def test_crop_offset_in_outputs(tmp_path, model):
    # Crop (10, 5, 40, 30): fake pose is (70, 30) in the cropped frame, plus offset (10, 5) -> (80, 35).
    _, out, _ = _run(tmp_path, model, recipe=AdjustmentRecipe(crop=(10, 5, 40, 30)))
    row = _h5(out).loc[7]
    assert (row[(SCORER, "eye_left", "x")], row[(SCORER, "eye_left", "y")]) == (80.0, 35.0)


def _json(out, stem="v"):
    return json.loads((out / f"{stem}_fintrack.json").read_text(encoding="utf-8"))


def test_json_records_settings(tmp_path, model):
    settings = AnnotationSettings(filters=FilterSettings(likelihood_cutoff=0.4))
    recipe = AdjustmentRecipe(brightness=5.0)
    _, out, _ = _run(tmp_path, model, recipe=recipe, settings=settings)
    d = _json(out)
    assert (d["model"]["name"], d["recipe"], d["settings"], d["app_version"], d["fps"], d["n_frames"]) == (
        "m1",
        recipe.to_dict(),
        settings.to_dict(),
        fintrack.__version__,
        30.0,
        20,
    )


def test_json_gap_filled_likelihood_is_zero(tmp_path, model):
    _, out, _ = _run(tmp_path, model)
    assert _json(out)["gap_filled_likelihood"] == 0.0


def test_json_date_is_iso_with_timezone(tmp_path, model):
    _, out, _ = _run(tmp_path, model)
    assert datetime.fromisoformat(_json(out)["date"]).tzinfo is not None


def _counting_filters(monkeypatch):
    calls = []
    real = annotate_mod.apply_filters

    def counting(track, settings):
        calls.append(1)
        return real(track, settings)

    monkeypatch.setattr(annotate_mod, "apply_filters", counting)
    return calls


def test_filters_applied_once_per_video(tmp_path, model, monkeypatch):
    calls = _counting_filters(monkeypatch)
    settings = AnnotationSettings(filters=FilterSettings(likelihood_cutoff=0.6))
    _run(tmp_path, model, names=("a.avi", "b.avi"), settings=settings, batch_size=4)
    assert len(calls) == 2


def test_filters_skipped_when_all_off(tmp_path, model, monkeypatch):
    calls = _counting_filters(monkeypatch)
    _run(tmp_path, model, settings=AnnotationSettings(filters=FILTERS_OFF), batch_size=4)
    assert calls == []


def test_cutoff_remove_writes_nan(tmp_path, model):
    settings = AnnotationSettings(filters=FilterSettings(likelihood_cutoff=0.6, cutoff_action="remove"))
    _, out, _ = _run(tmp_path, model, settings=settings)
    assert _h5(out).isna().to_numpy().all()


def _two_video_progress(tmp_path, model):
    seen: list[Progress] = []
    _run(tmp_path, model, names=("a.avi", "b.avi"), progress=seen.append, batch_size=4)
    return seen


def test_progress_monotonic(tmp_path, model):
    fractions = [p.fraction for p in _two_video_progress(tmp_path, model)]
    assert fractions == sorted(fractions)


def test_progress_ends_at_one(tmp_path, model):
    assert _two_video_progress(tmp_path, model)[-1].fraction == 1.0


def test_progress_messages_mention_video_index(tmp_path, model):
    assert any("Video 2/2" in p.message for p in _two_video_progress(tmp_path, model))


def test_cancel_returns_cancelled_result(tmp_path, model):
    token = CancelToken()
    _, _, results = _run(tmp_path, model, progress=lambda p: token.cancel(), cancel=token, batch_size=4)
    assert [(r.ok, r.error) for r in results] == [(False, "cancelled")]


def test_cancel_leaves_no_partial_outputs(tmp_path, model):
    token = CancelToken()
    _, out, _ = _run(tmp_path, model, progress=lambda p: token.cancel(), cancel=token, batch_size=4)
    leftovers = [p.name for p in out.iterdir() if "v" in p.stem or p.name.endswith(".part")] if out.exists() else []
    assert leftovers == []


def _missing_then_good(tmp_path, model):
    good = write_avi(tmp_path / "in" / "good.avi")
    missing = tmp_path / "in" / "missing.avi"
    results = annotate_videos(
        [(missing, AdjustmentRecipe()), (good, AdjustmentRecipe())], model, tmp_path / "out", predictor=FakePredictor()
    )
    return missing, results


def test_failed_video_reported_with_path(tmp_path, model):
    missing, results = _missing_then_good(tmp_path, model)
    assert (results[0].ok, str(missing) in (results[0].error or "")) == (False, True)


def test_run_continues_after_failed_video(tmp_path, model):
    _, results = _missing_then_good(tmp_path, model)
    assert (results[1].ok, sorted(p.name for p in results[1].outputs)) == (
        True,
        ["good_fintrack.csv", "good_fintrack.h5", "good_fintrack.json"],
    )


def test_failed_video_leaves_no_part_files(tmp_path, model):
    _missing_then_good(tmp_path, model)
    assert list((tmp_path / "out").rglob("*.part")) == []


def test_no_optional_outputs_unless_chosen(tmp_path, model):
    _, out, _ = _run(tmp_path, model)
    assert sorted(p.name for p in out.iterdir()) == ["v_fintrack.csv", "v_fintrack.h5", "v_fintrack.json"]


def test_run_history_round_trip(tmp_path):
    project = Project.create(tmp_path / "proj")
    project.add_run({"output_dir": "x", "videos": 2})
    assert Project.open(tmp_path / "proj").run_history()[-1] == {"output_dir": "x", "videos": 2}


def test_run_annotation_adapter(monkeypatch):
    calls = []

    def recorder(*args, **kwargs):
        calls.append((args, kwargs))
        return ["sentinel"]

    monkeypatch.setattr(annotate_mod, "annotate_videos", recorder)
    progress, cancel = object(), object()
    got = run_annotation(progress, cancel, ["v"], "model", "out", "settings")
    assert (got, calls) == (["sentinel"], [((["v"], "model", "out", "settings", progress, cancel, None), {})])
