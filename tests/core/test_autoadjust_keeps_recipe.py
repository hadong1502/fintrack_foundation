"""Spec-review fix (#1, story 22/25): auto_adjust starts from the video's current recipe. It keeps the crop, CLAHE,
invert and motion view, scores the candidates on the frames as the model sees them (cropped, with those settings), and
only varies brightness, contrast and gamma over the AUTO_GRID values.

Worked example (flat grey 100 frames, likelihood peaks at mean 185, apply_recipe order crop -> brightness/contrast ->
gamma -> CLAHE -> invert): the six grid candidates give 100, 130, 70, 67, 131, 86 without invert, so gamma 1.4 (131)
wins; with invert they give 155, 125, 185, 188, 124, 169, so brightness -30 (185) wins.
"""

from __future__ import annotations

import numpy as np
import pytest
from fakes import FakePredictor
from synthetic import write_avi_frames

from fintrack.core import KEYPOINTS, AdjustmentRecipe, Pose, apply_recipe, auto_adjust, open_video
from fintrack.core.autoadjust import AUTO_GRID

H, W = 48, 64


def _fake(target=185.0):
    def poses(frame):
        like = max(0.0, 1.0 - abs(float(frame.mean()) - target) / 255.0)
        return Pose(xy=np.zeros((len(KEYPOINTS), 2)), likelihood=np.full(len(KEYPOINTS), like))

    return FakePredictor(poses)


@pytest.fixture
def flat_video(tmp_path):
    with open_video(write_avi_frames(tmp_path / "flat.avi", [np.full((H, W), 100, np.uint8)] * 12)) as v:
        yield v


@pytest.fixture
def ramp_video(tmp_path):
    frames = [np.tile(np.linspace(40, 200, W).astype(np.uint8), (H, 1)) + i for i in range(12)]
    with open_video(write_avi_frames(tmp_path / "ramp.avi", frames)) as v:
        yield v


def _bcg(recipe):
    return (recipe.brightness, recipe.contrast, recipe.gamma)


def test_without_a_base_the_grid_winner_is_unchanged(flat_video):
    assert auto_adjust(flat_video, _fake(), n_frames=3, seed=0) == AdjustmentRecipe(gamma=1.4)


def test_the_current_invert_changes_which_grid_entry_wins_and_is_kept(flat_video):
    base = AdjustmentRecipe(invert=True)
    assert auto_adjust(flat_video, _fake(), n_frames=3, seed=0, base=base) == AdjustmentRecipe(
        brightness=-30.0, invert=True
    )


def test_crop_clahe_invert_and_motion_view_are_kept(ramp_video):
    background = np.zeros((H, W), np.uint8)
    base = AdjustmentRecipe(brightness=12.0, crop=(2, 2, 30, 30), clahe=2.0, invert=True, motion_view=True)
    out = auto_adjust(ramp_video, _fake(), n_frames=3, seed=0, background=background, base=base)
    assert (out.crop, out.clahe, out.invert, out.motion_view) == ((2, 2, 30, 30), 2.0, True, True)
    assert _bcg(out) in {_bcg(g) for g in AUTO_GRID}


def test_candidates_are_scored_on_the_cropped_frames(ramp_video):
    fake = _fake()
    auto_adjust(ramp_video, fake, n_frames=3, seed=0, base=AdjustmentRecipe(crop=(2, 2, 30, 20)))
    shapes = {frame.shape for call in fake.calls for frame in call[0]}
    assert shapes == {(20, 30)}


def test_each_candidate_is_the_base_with_the_grid_brightness_contrast_gamma(ramp_video):
    """The frames shown to the model for candidate k are apply_recipe(frame, base with grid k's b/c/g)."""
    fake = _fake()
    base = AdjustmentRecipe(crop=(2, 2, 30, 30), clahe=2.0, invert=True)
    auto_adjust(ramp_video, fake, n_frames=1, seed=3, base=base)
    assert len(fake.calls) == len(AUTO_GRID)
    (index,) = [i for i in range(ramp_video.n_frames)
                if np.array_equal(fake.calls[0][0][0], apply_recipe(ramp_video.frame(i), base))]
    raw = ramp_video.frame(index)
    for call, grid in zip(fake.calls, AUTO_GRID):
        expected = apply_recipe(raw, AdjustmentRecipe(
            brightness=grid.brightness, contrast=grid.contrast, gamma=grid.gamma,
            crop=base.crop, clahe=base.clahe, invert=base.invert,
        ))
        np.testing.assert_array_equal(call[0][0], expected)
