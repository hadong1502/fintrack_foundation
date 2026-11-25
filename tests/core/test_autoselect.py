"""Acceptance tests for auto-select (ticket #9; #1 user stories 42-43, acceptance criteria of #9).

Synthetic clips (64x48): 160 frames in 4 visual clusters of 40 frames (frame f is grey 80 * (f // 40)). Pixel
[0, 0] of frame f holds f, so FakePredictor can tell frames apart without the clusters changing visually (one
pixel of 3072). Everything the tests expect is a property stated in #9 (count, spacing, exclusion, the
uncertainty/variety halves) or arranged by the test itself; no number is taken from running the code.
"""

from __future__ import annotations

import numpy as np
import pytest
from fakes import FakePredictor
from synthetic import write_avi, write_avi_frames

from fintrack.core import KEYPOINTS, AdjustmentRecipe, Pose, VideoSource, auto_select, crop_offset

N = len(KEYPOINTS)


def _clip(path, n=160):
    frames = []
    for f in range(n):
        frame = np.full((48, 64), 80 * (f // 40), np.uint8)
        frame[0, 0] = f
        frames.append(frame)
    return write_avi_frames(path, frames)


def _predictor(low):
    """Likelihood 0.05 on frames in `low`, 0.9 elsewhere."""

    def poses(frame):
        lik = 0.05 if int(frame[0, 0]) in low else 0.9
        return Pose(xy=np.full((N, 2), 10.0), likelihood=np.full(N, lik))

    return FakePredictor(poses)


@pytest.fixture
def videos(tmp_path):
    a, b = VideoSource(_clip(tmp_path / "a.avi")), VideoSource(_clip(tmp_path / "b.avi"))
    yield {"a": a, "b": b}
    a.close()
    b.close()


@pytest.fixture
def recipes():
    return {"a": AdjustmentRecipe(), "b": AdjustmentRecipe()}


def _gaps_ok(frames, spacing):
    s = sorted(frames)
    return all(y - x >= spacing for x, y in zip(s, s[1:]))


def test_returns_n_frames_for_every_video(videos, recipes):
    out = auto_select(videos, recipes, 6, _predictor(set()))
    assert {k: len(v) for k, v in out.items()} == {"a": 6, "b": 6}


def test_frames_are_unique_valid_python_ints(videos, recipes):
    out = auto_select(videos, recipes, 8, _predictor(set()))["a"]
    assert (len(set(out)), all(type(f) is int and 0 <= f < 160 for f in out)) == (8, True)


def test_without_predictor_returns_n_frames_by_variety(videos, recipes):
    out = auto_select(videos, recipes, 6)
    assert {k: len(v) for k, v in out.items()} == {"a": 6, "b": 6}


def test_without_predictor_covers_every_visual_cluster(videos, recipes):
    out = auto_select(videos, recipes, 4)["a"]
    assert {f // 40 for f in out} == {0, 1, 2, 3}


def test_half_by_uncertainty_picks_the_least_certain_frames(videos, recipes):
    low = {2, 14, 26, 38}  # exactly n/2 frames, 12 apart (>= the default spacing 10)
    out = auto_select(videos, recipes, 8, _predictor(low))["a"]
    assert low <= set(out)


def test_half_by_variety_still_covers_every_visual_cluster(videos, recipes):
    low = {2, 14, 26, 38}  # all four uncertain frames sit in cluster 0
    out = auto_select(videos, recipes, 8, _predictor(low))["a"]
    assert {f // 40 for f in out} == {0, 1, 2, 3}


def test_uncertain_frames_are_found_in_every_video(videos, recipes):
    out = auto_select(videos, recipes, 4, _predictor({5, 100}))
    assert all({5, 100} <= set(v) for v in out.values())


def test_default_minimum_spacing_is_10_frames(videos, recipes):
    low = set(range(60, 80))  # a dense block of uncertain frames: spacing must thin it out
    out = auto_select(videos, recipes, 8, _predictor(low))
    assert all(_gaps_ok(v, 10) for v in out.values())


def test_custom_minimum_spacing_is_respected(videos, recipes):
    low = set(range(60, 100))
    out = auto_select(videos, recipes, 8, _predictor(low), min_spacing=15)
    assert all(_gaps_ok(v, 15) for v in out.values())


def test_minimum_spacing_holds_for_variety_only(videos, recipes):
    out = auto_select(videos, recipes, 8, None, min_spacing=15)
    assert all(_gaps_ok(v, 15) for v in out.values())


def test_dense_uncertain_block_still_yields_n_frames(videos, recipes):
    out = auto_select(videos, recipes, 8, _predictor(set(range(60, 80))))
    assert all(len(v) == 8 for v in out.values())


def test_excluded_frames_are_never_proposed_even_when_uncertain(videos, recipes):
    low = {2, 14, 26, 38}
    out = auto_select(videos, recipes, 8, _predictor(low), exclude={"a": low})
    assert not low & set(out["a"])


def test_exclusion_applies_per_video(videos, recipes):
    out = auto_select(videos, recipes, 8, _predictor({2, 14, 26, 38}), exclude={"a": {2, 14, 26, 38}})
    assert {2, 14, 26, 38} <= set(out["b"])


def test_excluded_frames_are_not_proposed_by_variety_either(videos, recipes):
    excluded = set(range(0, 160, 2))
    out = auto_select(videos, recipes, 6, None, exclude={"a": excluded})
    assert not excluded & set(out["a"]) and len(out["a"]) == 6


def test_exclusion_still_returns_n_frames(videos, recipes):
    out = auto_select(videos, recipes, 8, _predictor({2, 14, 26, 38}), exclude={"a": {2, 14, 26, 38}})
    assert len(out["a"]) == 8


def test_same_seed_gives_same_selection(videos, recipes):
    first = auto_select(videos, recipes, 6, None, seed=3)
    assert auto_select(videos, recipes, 6, None, seed=3) == first


def test_asking_for_more_than_fits_respects_spacing_and_never_exceeds_n(tmp_path):
    with VideoSource(write_avi(tmp_path / "s.avi", n=25)) as short:  # room for 3 frames 10 apart
        out = auto_select({"s": short}, {"s": AdjustmentRecipe()}, 20, None)["s"]
    assert 1 <= len(out) <= 3 and _gaps_ok(out, 10)


def test_each_predict_call_uses_one_recipe_offset_and_its_own_crops(videos):
    cropped = AdjustmentRecipe(crop=(10, 5, 30, 20))  # (x, y, w, h)
    predictor = _predictor(set())
    auto_select(videos, {"a": cropped, "b": AdjustmentRecipe()}, 4, predictor)
    shape_by_offset = {(0.0, 0.0): (48, 64), tuple(map(float, crop_offset(cropped))): (20, 30)}
    assert predictor.calls and all(
        {f.shape for f in frames} == {shape_by_offset[tuple(map(float, off))]} for frames, _, off in predictor.calls
    )


@pytest.mark.model
@pytest.mark.slow
def test_real_model_small_run_returns_spaced_frames_per_video(tmp_path, base_info):
    from fintrack.core import Predictor

    with VideoSource(write_avi(tmp_path / "m.avi", n=15)) as clip:
        out = auto_select({"m": clip}, {"m": AdjustmentRecipe()}, 2, Predictor(base_info, "cpu"), min_spacing=5, seed=0)
    assert (len(out["m"]), _gaps_ok(out["m"], 5)) == (2, True)


# --- fix round 1: balanced halves, bounded cost, spacing against the existing selection ---


def _tight_predictor():
    """Likelihood 0.05 on frames = 3 (mod 10), 0.9 elsewhere: ten uncertain frames, 10 apart."""

    def poses(frame):
        lik = 0.05 if int(frame[0, 0]) % 10 == 3 else 0.9
        return Pose(xy=np.full((N, 2), 10.0), likelihood=np.full(N, lik))

    return FakePredictor(poses)


def test_short_clip_keeps_both_uncertainty_and_variety_picks(tmp_path):
    with VideoSource(_clip(tmp_path / "t.avi", n=100)) as clip:  # only 13 frames fit at spacing 8
        out = auto_select({"t": clip}, {"t": AdjustmentRecipe()}, 20, _tight_predictor(), min_spacing=8, seed=0)["t"]
    uncertain = [f for f in out if f % 10 == 3]
    variety = [f for f in out if f % 10 != 3]
    assert len(out) >= 9 and 5 <= len(uncertain) <= 7 and len(variety) >= 3 and _gaps_ok(out, 8)


def test_long_video_scores_a_bounded_number_of_frames(tmp_path):
    predictor = _predictor(set())
    with VideoSource(write_avi(tmp_path / "long.avi", n=2000)) as clip:
        out = auto_select({"v": clip}, {"v": AdjustmentRecipe()}, 20, predictor, seed=0)["v"]
    sent = sum(len(frames) for frames, _, _ in predictor.calls)
    assert 0 < sent <= 200 and len(out) == 20


def test_proposals_keep_min_spacing_from_the_existing_selection(videos, recipes):
    out = auto_select(videos, recipes, 8, None, selected={"a": [50]}, seed=0)["a"]
    assert all(abs(f - 50) >= 10 for f in out) and len(out) == 8


def test_uncertain_frames_near_the_existing_selection_are_skipped(videos, recipes):
    out = auto_select(videos, recipes, 8, _predictor({45, 52, 100}), selected={"a": [50]}, seed=0)["a"]
    assert 100 in out and not {45, 52} & set(out) and all(abs(f - 50) >= 10 for f in out)
