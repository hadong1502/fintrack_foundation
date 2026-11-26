"""Round-2 R2-1 (#1 story 27): a likelihood cut-off in "flag" mode writes <stem>_fintrack_flags.csv next to the pose
files (index = frame number, one 0/1 column per keypoint in KEYPOINTS order, 1 = flagged) and records it in the .json.
Remove mode or no cut-off: no flags file, "flags": null. The flags file obeys the same safe-overwrite rules.

Known likelihoods: write_avi frame i is grey 10*i, so the fake pose of frame i gives keypoint k the likelihood
((i + k) % 10) / 10. With the cut-off 0.45 a point is flagged exactly when (i + k) % 10 <= 4 (worked by hand from that
formula; 0.45 lies between two likelihood steps, so no float rounding decides a case).
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest
from fakes import FakePredictor
from synthetic import write_avi

from fintrack.core import (
    KEYPOINTS,
    AdjustmentRecipe,
    AnnotationSettings,
    CancelToken,
    FilterSettings,
    ModelInfo,
    Pose,
    annotate_videos,
    output_paths,
)

N_FRAMES = 20
N = len(KEYPOINTS)
CUTOFF = 0.45


def _pose(frame: np.ndarray) -> Pose:
    i = int(round(float(frame.mean()) / 10))
    xy = np.tile([5.0, 6.0], (N, 1))
    return Pose(xy=xy, likelihood=np.array([((i + k) % 10) / 10 for k in range(N)]))


EXPECTED = np.array([[1 if (i + k) % 10 <= 4 else 0 for k in range(N)] for i in range(N_FRAMES)])


@pytest.fixture
def model(tmp_path):
    return ModelInfo(name="m1", path=tmp_path, keypoints=KEYPOINTS)


def _settings(cutoff=CUTOFF, action="flag"):
    return AnnotationSettings(tail_chain=False, filters=FilterSettings(likelihood_cutoff=cutoff, cutoff_action=action))


def _run(tmp_path, model, settings, **kwargs):
    src = tmp_path / "in" / "v.avi"
    if not src.exists():
        write_avi(src, n=N_FRAMES, size=(64, 48))
    out = tmp_path / "out"
    kwargs.setdefault("predictor", FakePredictor(_pose))
    results = annotate_videos([(src, AdjustmentRecipe())], model, out, settings, **kwargs)
    return src, out, results


def _json(out):
    return json.loads((out / "v_fintrack.json").read_text(encoding="utf-8"))


def test_output_paths_has_a_flags_file():
    assert output_paths(["a/v.avi"], "out")[0]["flags"].as_posix() == "out/v_fintrack_flags.csv"


def test_flag_mode_writes_the_flags_file(tmp_path, model):
    _, out, results = _run(tmp_path, model, _settings())
    assert results[0].ok, results[0].error
    flags = pd.read_csv(out / "v_fintrack_flags.csv", index_col=0)
    assert (list(flags.columns), list(flags.index), flags.shape) == (list(KEYPOINTS), list(range(N_FRAMES)), (20, N))


def test_flags_are_one_exactly_where_likelihood_is_below_the_cutoff(tmp_path, model):
    _, out, _ = _run(tmp_path, model, _settings())
    flags = pd.read_csv(out / "v_fintrack_flags.csv", index_col=0)
    np.testing.assert_array_equal(flags.to_numpy(), EXPECTED)


def test_json_records_the_flags(tmp_path, model):
    _, out, _ = _run(tmp_path, model, _settings())
    assert _json(out)["flags"] == {
        "file": "v_fintrack_flags.csv",
        "cutoff": CUTOFF,
        "flagged_points": int(EXPECTED.sum()),
        "flagged_frames": int(EXPECTED.any(axis=1).sum()),
    }


def test_flags_file_is_listed_in_the_outputs(tmp_path, model):
    _, out, results = _run(tmp_path, model, _settings())
    assert (out / "v_fintrack_flags.csv" in results[0].outputs, "v_fintrack_flags.csv" in _json(out)["outputs"]) == (
        True,
        True,
    )


def test_pose_files_keep_the_plain_deeplabcut_layout_in_flag_mode(tmp_path, model):
    _, out, _ = _run(tmp_path, model, _settings())
    df = pd.read_hdf(out / "v_fintrack.h5", "df_with_missing")
    assert (list(dict.fromkeys(df.columns.get_level_values(2))), df.shape) == (["x", "y", "likelihood"], (20, 3 * N))
    np.testing.assert_allclose(df.xs("likelihood", axis=1, level=2).to_numpy(), _likelihoods())


def _likelihoods():
    return np.array([[((i + k) % 10) / 10 for k in range(N)] for i in range(N_FRAMES)])


@pytest.mark.parametrize("settings", [_settings(action="remove"), _settings(cutoff=None)], ids=["remove", "no-cutoff"])
def test_no_flags_file_without_flag_mode(tmp_path, model, settings):
    _, out, results = _run(tmp_path, model, settings)
    assert (results[0].ok, (out / "v_fintrack_flags.csv").exists(), _json(out)["flags"]) == (True, False, None)


def test_rerun_without_flag_mode_removes_the_old_flags_file(tmp_path, model):
    _run(tmp_path, model, _settings())
    _, out, results = _run(tmp_path, model, _settings(action="remove"))
    assert (results[0].ok, sorted(p.name for p in out.iterdir())) == (
        True,
        ["v_fintrack.csv", "v_fintrack.h5", "v_fintrack.json"],
    )


def test_locked_old_flags_file_fails_fast_and_keeps_the_old_files(tmp_path, model, monkeypatch):
    src, out, _ = _run(tmp_path, model, _settings())
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    real = os.replace

    def locked(a, b, *args, **kwargs):
        if str(a).endswith("_fintrack_flags.csv"):
            raise PermissionError(13, "Access is denied", str(a))
        return real(a, b, *args, **kwargs)

    monkeypatch.setattr(os, "replace", locked)
    monkeypatch.setattr(os, "rename", locked)
    fake = FakePredictor(_pose)
    results = annotate_videos([(src, AdjustmentRecipe())], model, out, _settings(), predictor=fake)
    monkeypatch.undo()
    assert (results[0].ok, results[0].error, len(fake.calls)) == (
        False,
        "Cannot replace v_fintrack_flags.csv: it is open in another program",
        0,
    )
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_failure_while_swapping_restores_the_old_flags_file(tmp_path, model, monkeypatch):
    src, out, _ = _run(tmp_path, model, _settings(cutoff=0.95))
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    real = os.replace

    def flaky(a, b, *args, **kwargs):
        if str(a).endswith("_fintrack_flags.csv.part"):
            raise OSError("disk went away")
        return real(a, b, *args, **kwargs)

    monkeypatch.setattr(os, "replace", flaky)
    results = annotate_videos([(src, AdjustmentRecipe())], model, out, _settings(), predictor=FakePredictor(_pose))
    monkeypatch.undo()
    assert results[0].ok is False
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_cancel_leaves_no_flags_file(tmp_path, model):
    token = CancelToken()
    _, out, results = _run(tmp_path, model, _settings(), progress=lambda p: token.cancel(), cancel=token, batch_size=4)
    leftovers = [p.name for p in out.iterdir()] if out.exists() else []
    assert ([(r.ok, r.error) for r in results], leftovers) == ([(False, "cancelled")], [])


def test_readme_describes_the_flags_file():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")
    assert ("_fintrack_flags.csv" in text, "## Annotate outputs" in text) == (True, True)
