"""Regression tests for the task 2 review (fix round 1): output names, early folder check, rollback, predictor use."""

from __future__ import annotations

import os

import pandas as pd
import pytest
from fakes import FakePredictor
from synthetic import write_avi

import fintrack.core.annotate as annotate_mod
import fintrack.core.predictor as predictor_mod
from fintrack.core import KEYPOINTS, AdjustmentRecipe, AnnotationSettings, CancelToken, ModelInfo, annotate_videos, output_paths
from fintrack.core.errors import ModelError


@pytest.fixture
def model(tmp_path):
    return ModelInfo(name="m1", path=tmp_path, keypoints=KEYPOINTS)


def _videos(tmp_path, rels):
    return [(write_avi(tmp_path / "in" / r), AdjustmentRecipe()) for r in rels]


def test_suffixed_stem_does_not_collide_with_numbered_duplicate():
    got = output_paths(["a/v.avi", "b/v.avi", "c/v_2.avi"], "out")
    assert len({p["h5"] for p in got}) == 3


def test_case_only_stem_difference_gets_distinct_outputs():
    got = output_paths(["a/V.avi", "b/v.avi"], "out")
    assert len({str(p["h5"]).casefold() for p in got}) == 2


def test_run_over_colliding_names_writes_three_h5(tmp_path, model):
    vids = _videos(tmp_path, ["a/v.avi", "b/v.avi", "c/v_2.avi"])
    out = tmp_path / "out"
    annotate_videos(vids, model, out, predictor=FakePredictor())
    assert len(list(out.glob("*.h5"))) == 3


def test_unwritable_output_dir_fails_every_video_before_inference(tmp_path, model):
    out = tmp_path / "out"
    out.write_text("a file, not a folder")
    fake = FakePredictor()
    results = annotate_videos(_videos(tmp_path, ["a.avi", "b.avi"]), model, out, predictor=fake)
    assert (
        [r.ok for r in results],
        all("Cannot write to output folder" in (r.error or "") and "\n" not in r.error for r in results),
        len(fake.calls),
    ) == ([False, False], True, 0)


def test_failed_rename_rolls_back_finished_files(tmp_path, model, monkeypatch):
    real = os.replace
    n = []

    def flaky(src, dst):
        n.append(1)
        if len(n) == 2:
            raise OSError("disk went away")
        return real(src, dst)

    monkeypatch.setattr(annotate_mod.os, "replace", flaky)
    results = annotate_videos(_videos(tmp_path, ["v.avi"]), model, tmp_path / "out", predictor=FakePredictor())
    assert (results[0].ok, sorted(p.name for p in (tmp_path / "out").iterdir())) == (False, [])


def test_predictor_loaded_once_and_failure_reported_for_every_video(tmp_path, model, monkeypatch):
    built = []

    class Boom:
        def __init__(self, *a, **k):
            built.append(1)
            raise ModelError("boom")

    monkeypatch.setattr(predictor_mod, "Predictor", Boom)
    results = annotate_videos(_videos(tmp_path, ["a.avi", "b.avi"]), model, tmp_path / "out")
    assert (len(built), ["boom" in (r.error or "") for r in results]) == (1, [True, True])


def test_caller_predictor_batch_size_restored(tmp_path, model):
    p = FakePredictor()
    p.batch_size = 7
    annotate_videos(_videos(tmp_path, ["v.avi"]), model, tmp_path / "out", predictor=p, batch_size=4)
    assert p.batch_size == 7


def test_h5_is_table_format_with_int64_index(tmp_path, model):
    out = tmp_path / "out"
    annotate_videos(_videos(tmp_path, ["v.avi"]), model, out, predictor=FakePredictor())
    h5 = out / "v_fintrack.h5"
    with pd.HDFStore(h5, mode="r") as store:
        is_table = store.get_storer("df_with_missing").is_table
    assert (is_table, str(pd.read_hdf(h5, "df_with_missing").index.dtype)) == (True, "int64")


def test_cancel_during_final_report_discards_video(tmp_path, model):
    token = CancelToken()

    def progress(p):
        if "frame 20/20" in p.message:
            token.cancel()

    out = tmp_path / "out"
    results = annotate_videos(
        _videos(tmp_path, ["v.avi"]), model, out, progress=progress, cancel=token, predictor=FakePredictor(), batch_size=4
    )
    assert ([(r.ok, r.error) for r in results], list(out.iterdir()) if out.exists() else []) == ([(False, "cancelled")], [])


def test_failed_csv_write_leaves_no_files(tmp_path, model, monkeypatch):
    def broken(self, *a, **k):
        raise OSError("csv failed")

    monkeypatch.setattr(pd.DataFrame, "to_csv", broken)
    out = tmp_path / "out"
    results = annotate_videos(_videos(tmp_path, ["v.avi"]), model, out, predictor=FakePredictor())
    assert (results[0].ok, list(out.iterdir())) == (False, [])
