"""Final review fixes for ticket #12: safe overwrite (I1), unreadable frames (I4), report thumbnails and legend (F2, F3)."""

from __future__ import annotations

import base64
import json
import os
import re

import cv2
import numpy as np
import pandas as pd
import pytest
from fakes import FakePredictor
from synthetic import write_avi

import fintrack.core.annotate as annotate_mod
from fintrack.core import (
    GAP_FILLED_LIKELIHOOD,
    KEYPOINTS,
    AdjustmentRecipe,
    AnnotationSettings,
    ModelInfo,
    PoseTrack,
    annotate_videos,
    output_paths,
)
from fintrack.core.annotate_outputs import write_quality_report
from fintrack.core.filters import FilterSettings
from fintrack.core.keypoints import KEYPOINT_COLORS
from fintrack.core.video import VideoSource

N = len(KEYPOINTS)


@pytest.fixture
def model(tmp_path):
    return ModelInfo(name="m1", path=tmp_path, keypoints=KEYPOINTS)


def _first_run(tmp_path, model, n=10, **kw):
    src = write_avi(tmp_path / "in" / "v.avi", n=n, size=(64, 48))
    out = tmp_path / "out"
    settings = AnnotationSettings(**kw)
    results = annotate_videos([(src, AdjustmentRecipe())], model, out, settings, predictor=FakePredictor())
    assert results[0].ok, results[0].error
    return src, out, settings


def _snapshot(paths):
    return {k: p.read_bytes() for k, p in paths.items() if k in ("h5", "csv", "json")}


# --- I1: safe overwrite ------------------------------------------------------------------------


def test_locked_csv_fails_fast_and_keeps_old_files(tmp_path, model, monkeypatch):
    src, out, settings = _first_run(tmp_path, model)
    paths = output_paths([src], out)[0]
    before = _snapshot(paths)
    real = os.replace

    def locked(a, b, *args, **kwargs):
        if str(a).endswith("_fintrack.csv"):
            raise PermissionError(13, "Access is denied", str(a))
        return real(a, b, *args, **kwargs)

    monkeypatch.setattr(os, "replace", locked)
    monkeypatch.setattr(os, "rename", locked)
    fake = FakePredictor()
    results = annotate_videos([(src, AdjustmentRecipe())], model, out, settings, predictor=fake)
    monkeypatch.undo()
    assert (
        results[0].ok,
        results[0].error,
        len(fake.calls),
        _snapshot(paths) == before,
        sorted(p.name for p in out.iterdir()),
    ) == (
        False,
        "Cannot replace v_fintrack.csv: it is open in another program",
        0,
        True,
        sorted(p.name for p in paths.values() if p.exists()),
    )


def test_failure_mid_swap_restores_old_files(tmp_path, model, monkeypatch):
    src, out, settings = _first_run(tmp_path, model)
    paths = output_paths([src], out)[0]
    before = _snapshot(paths)
    real = os.replace

    def flaky(a, b, *args, **kwargs):
        if str(a).endswith("_fintrack.json.part"):
            raise OSError("disk went away")
        return real(a, b, *args, **kwargs)

    monkeypatch.setattr(os, "replace", flaky)
    results = annotate_videos([(src, AdjustmentRecipe())], model, out, settings, predictor=FakePredictor())
    monkeypatch.undo()
    assert (results[0].ok, _snapshot(paths) == before, sorted(p.name for p in out.iterdir())) == (
        False,
        True,
        ["v_fintrack.csv", "v_fintrack.h5", "v_fintrack.json"],
    )


def test_successful_overwrite_leaves_no_old_files(tmp_path, model):
    src, out, _settings = _first_run(tmp_path, model)
    new = AnnotationSettings(quality_report=True)
    results = annotate_videos([(src, AdjustmentRecipe())], model, out, new, predictor=FakePredictor())
    names = sorted(p.name for p in out.iterdir())
    assert (results[0].ok, names) == (
        True,
        ["v_fintrack.csv", "v_fintrack.h5", "v_fintrack.json", "v_fintrack_quality.html"],
    )
    assert json.loads(output_paths([src], out)[0]["json"].read_text())["settings"]["quality_report"] is True


# --- I4: unreadable frames ---------------------------------------------------------------------


def _break_frames(monkeypatch, bad):
    real = VideoSource.frame

    def frame(self, index):
        if index in bad:
            raise OSError(f"Cannot read frame {index}")
        return real(self, index)

    monkeypatch.setattr(VideoSource, "frame", frame)


def test_unreadable_frames_are_nan_rows_and_a_warning(tmp_path, model, monkeypatch):
    src = write_avi(tmp_path / "in" / "v.avi", n=12, size=(64, 48))
    _break_frames(monkeypatch, {5, 6, 7})
    fake = FakePredictor()
    settings = AnnotationSettings(labeled_video=True, quality_report=True)
    results = annotate_videos([(src, AdjustmentRecipe())], model, tmp_path / "out", settings, predictor=fake)
    paths = output_paths([src], tmp_path / "out")[0]
    df = pd.read_hdf(paths["h5"])
    record = json.loads(paths["json"].read_text())
    predicted = sum(len(c[0]) for c in fake.calls)
    assert (
        results[0].ok,
        results[0].error,
        len(df),
        bool(df.iloc[5:8].isna().all().all()),
        bool(df.iloc[[0, 4, 8, 11]].notna().all().all()),
        record["unreadable_frames"],
        predicted,
        paths["labeled"].exists() and paths["quality"].exists(),
    ) == (True, "3 unreadable frames", 12, True, True, [5, 6, 7], 9, True)


def test_no_unreadable_frames_gives_empty_list_and_no_warning(tmp_path, model):
    src, out, _ = _first_run(tmp_path, model)
    assert json.loads(output_paths([src], out)[0]["json"].read_text())["unreadable_frames"] == []


def test_video_with_no_readable_frame_fails(tmp_path, model, monkeypatch):
    src = write_avi(tmp_path / "in" / "v.avi", n=6, size=(64, 48))
    _break_frames(monkeypatch, set(range(6)))
    out = tmp_path / "out"
    results = annotate_videos([(src, AdjustmentRecipe())], model, out, predictor=FakePredictor())
    assert (results[0].ok, "No frame" in (results[0].error or ""), list(out.iterdir())) == (False, True, [])


# --- F2, F3: quality report --------------------------------------------------------------------


def _thumb_images(html):
    out = []
    for m in re.finditer(r'src="data:image/jpeg;base64,([^"]+)"', html):
        buf = np.frombuffer(base64.b64decode(m.group(1)), np.uint8)
        out.append(cv2.imdecode(buf, cv2.IMREAD_COLOR))
    return out


def test_thumbnail_is_cropped_to_the_fish_and_shows_keypoint_colours(tmp_path):
    src = write_avi(tmp_path / "v.avi", n=3, size=(640, 480))
    pos = np.array([[10.0 + 8 * k, 12.0 + 4 * k] for k in range(N)])  # in the top-left corner
    xy = np.tile(pos, (3, 1, 1))
    track = PoseTrack(frames=np.arange(3), xy=xy, likelihood=np.full((3, N), 0.9))
    flags = np.zeros((3, N), bool)
    flags[1, 0] = True
    out = tmp_path / "q.html"
    with VideoSource(src) as video:
        write_quality_report(video, track, flags, out, "t")
    images = _thumb_images(out.read_text(encoding="utf-8"))
    assert len(images) == 1 and images[0].shape[1] == 320
    img = images[0].astype(int)
    missing = []
    for name, (r, g, b) in KEYPOINT_COLORS.items():
        if name == "eye_left":
            continue  # flagged: a ring, its centre is background
        dist = np.abs(img - np.array([b, g, r])).sum(axis=2)
        if dist.min() > 60:
            missing.append(name)
    assert missing == []
    assert images[0].shape[0] < 480  # cropped, not the whole frame scaled


def _report(tmp_path, track, flags, **kw):
    src = write_avi(tmp_path / "v.avi", n=len(track.frames), size=(64, 48))
    out = tmp_path / "q.html"
    with VideoSource(src) as video:
        write_quality_report(video, track, flags, out, "t", **kw)
    return out.read_text(encoding="utf-8")


def _track(n=5):
    pos = np.array([[10.0 + 3 * k, 10.0 + k] for k in range(N)])
    return PoseTrack(frames=np.arange(n), xy=np.tile(pos, (n, 1, 1)), likelihood=np.full((n, N), 0.8))


def test_report_has_legend_definitions_filters_and_zero_based_note(tmp_path):
    html = _report(tmp_path, _track(), np.zeros((5, N), bool), filters=FilterSettings(0.5, "remove", 40.0, 5))
    for text in (
        "Legend",
        "Filled dot: the point was kept",
        "Ring: the point is flagged",
        "No dot: the point is missing",
        "<b>Flagged</b>:",
        "<b>Missing</b>:",
        "likelihood cut-off: 0.5 (remove)",
        "speed limit: 40 px/frame",
        "gap fill: 5 frames",
        "Frame numbers start at 0",
    ):
        assert text in html, text


def test_report_excludes_gap_filled_from_mean_and_has_filled_column(tmp_path):
    track = _track()
    track.likelihood[0, 0] = GAP_FILLED_LIKELIHOOD  # one of five frames of eye_left was filled
    flags = np.zeros((5, N), bool)
    flags[0, 0] = True
    html = _report(tmp_path, track, flags)
    row = re.search(r"<tr><td>eye_left</td>(.*?)</tr>", html).group(1)
    cells = re.findall(r"<td>([^<]*)</td>", row)
    assert ("% filled" in html, cells) == (True, ["0.800", "20.0", "0.0", "20.0"])
