"""Acceptance tests for the labeled video and quality report (#1 ticket #12, task 3; user story 37)."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from fakes import FakePredictor
from synthetic import write_avi

from fintrack.core import (
    KEYPOINTS,
    AdjustmentRecipe,
    AnnotationSettings,
    CancelToken,
    ModelInfo,
    PoseTrack,
    annotate_videos,
    output_paths,
)
from fintrack.core.annotate_outputs import frames_to_check, write_labeled_video, write_quality_report
from fintrack.core.video import VideoSource

N = len(KEYPOINTS)


def _track(n_frames=20, likelihood=0.9):
    """Keypoint k sits at (10 + 3k, 10 + k): inside a 64x48 video."""
    pos = np.array([[10.0 + 3 * k, 10.0 + k] for k in range(N)])
    xy = np.tile(pos, (n_frames, 1, 1))
    return PoseTrack(frames=np.arange(n_frames), xy=xy, likelihood=np.full((n_frames, N), likelihood))


def _flags(n_frames, counts):
    flags = np.zeros((n_frames, N), bool)
    for frame, count in counts.items():
        flags[frame, :count] = True
    return flags


def test_frames_to_check_order():
    track = _track()
    track.likelihood[12, :] = 0.5  # lower mean likelihood than frame 3, same flag count
    flags = _flags(20, {3: 2, 7: 5, 12: 2})
    assert frames_to_check(track, flags) == [7, 12, 3]


def test_frames_to_check_limit_and_clean():
    clean = frames_to_check(_track(), _flags(20, {}))
    limited = frames_to_check(_track(30), _flags(30, {f: 1 for f in range(30)}), n=20)
    assert (clean, len(limited)) == ([], 20)


def test_labeled_video_readable(tmp_path):
    src = write_avi(tmp_path / "v.avi", n=20, size=(64, 48), fps=30.0)
    out = tmp_path / "labeled.mp4"
    with VideoSource(src) as video:
        write_labeled_video(video, _track(), _flags(20, {}), out)
        original = int(video.frame(5)[10, 10])  # keypoint 0 sits at x=10, y=10
    cap = cv2.VideoCapture(str(out))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    # Frame 5 is uniform grey 50; the magenta dot at the keypoint must differ far beyond mp4v compression noise.
    assert (len(frames), frames[0].shape[:2], int(np.abs(frames[5][10, 10].astype(int) - original).max()) > 60) == (
        20,
        (48, 64),
        True,
    )


def test_quality_report_self_contained(tmp_path):
    src = write_avi(tmp_path / "v.avi", n=20, size=(64, 48))
    out = tmp_path / "q.html"
    with VideoSource(src) as video:
        write_quality_report(video, _track(), _flags(20, {7: 3}), out, "My title")
    html = out.read_text(encoding="utf-8")
    low = html.lower()  # "frame 7" is matched case-insensitively
    assert (
        all(k in html for k in KEYPOINTS),
        "frame 7" in low,
        "data:image/jpeg;base64," in html,
        any(bad in html for bad in ("http://", "https://", 'src="file')),
    ) == (True, True, True, False)


@pytest.fixture
def model(tmp_path):
    return ModelInfo(name="m1", path=tmp_path, keypoints=KEYPOINTS)


def _run(tmp_path, model, settings, **kwargs):
    src = write_avi(tmp_path / "in" / "v.avi", n=20, size=(64, 48), fps=30.0)
    out = tmp_path / "out"
    results = annotate_videos([(src, AdjustmentRecipe())], model, out, settings, predictor=FakePredictor(), **kwargs)
    return src, out, results


def test_annotate_writes_optional_outputs_when_chosen(tmp_path, model):
    src, out, results = _run(tmp_path, model, AnnotationSettings(labeled_video=True, quality_report=True))
    paths = output_paths([src], out)[0]
    wanted = [paths["labeled"], paths["quality"]]
    record = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert (
        all(p.is_file() for p in wanted),
        all(p in results[0].outputs for p in wanted),
        all(p.name in record["outputs"] for p in wanted),
    ) == (True, True, True)


def test_cancel_during_labeled_video_leaves_no_files(tmp_path, model):
    token = CancelToken()
    out = tmp_path / "out"

    def progress(p):
        # Cancel once the run is past 0.85 of the video and the output folder already holds files (the labeled
        # video's .part): the cancel lands in the labeled-video stage.
        if p.fraction > 0.85 and out.exists() and any(out.iterdir()):
            token.cancel()

    _run(tmp_path, model, AnnotationSettings(labeled_video=True), progress=progress, cancel=token)
    assert [p.name for p in out.iterdir()] == []
