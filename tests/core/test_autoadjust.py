"""Acceptance tests for auto_adjust (ticket #8; #1 user story 22).

FakePredictor (tests/fakes.py) gets a likelihood that depends on the frame it is shown, so the best recipe is
known from the fake alone. Videos are constant-grey (or fixed-gradient) frames, so every frame the sampler might
pick is identical and the outcome does not depend on which random frames were drawn; expected values are
derived from the fake's likelihood function and apply_recipe (ticket #4), never from running auto_adjust.

Operational definition of "readable for a person" (ticket #8, acceptance criterion 1): the adjusted frame keeps
its texture (std >= 15 grey levels) and at most 25% of its pixels are clipped to 0 or 255. A gradient frame
60..200 has std ~40 and no clipped pixels, so a recipe that pushes brightness/contrast to the ends of the
allowed ranges fails this and a mild one passes.
"""

from __future__ import annotations

import numpy as np
import pytest
from fakes import FakePredictor
from synthetic import write_avi, write_avi_frames

from fintrack.core import KEYPOINTS, AdjustmentRecipe, Pose, apply_recipe, auto_adjust, open_video

H, W = 48, 64
MAX_FRAMES_PER_RUN = 50  # "a few seconds": <= ~10 s at the GPU's 0.15-0.2 s/frame (run-state carry_in)


def _fake(likelihood):
    """FakePredictor whose likelihood is likelihood(frame) for every keypoint."""
    def poses(frame):
        return Pose(xy=np.zeros((len(KEYPOINTS), 2)), likelihood=np.full(len(KEYPOINTS), float(likelihood(frame))))
    return FakePredictor(poses)


def _peak(target):
    return lambda frame: max(0.0, 1.0 - abs(float(frame.mean()) - target) / 255.0)


def _n_predicted(fake):
    return sum(len(call[0]) for call in fake.calls)


@pytest.fixture
def flat_video(tmp_path):
    with open_video(write_avi_frames(tmp_path / "flat.avi", [np.full((H, W), 100, np.uint8)] * 12)) as v:
        yield v


@pytest.fixture
def gradient_video(tmp_path):
    frame = np.tile(np.linspace(60, 200, W).astype(np.uint8), (H, 1))
    with open_video(write_avi_frames(tmp_path / "grad.avi", [frame] * 12)) as v:
        yield v, frame


@pytest.fixture
def ramp_video(tmp_path):
    with open_video(write_avi(tmp_path / "ramp.avi", n=20, size=(W, H))) as v:
        yield v


def test_returns_an_adjustment_recipe(flat_video):
    assert isinstance(auto_adjust(flat_video, _fake(_peak(150)), seed=0), AdjustmentRecipe)


@pytest.mark.parametrize("target", [40, 150, 230])
def test_best_recipe_has_the_highest_mean_likelihood_in_its_grid(flat_video, target):
    """Every frame the predictor saw is a candidate; the winner's adjusted frame scores the maximum of them."""
    likelihood = _peak(target)
    fake = _fake(likelihood)
    recipe = auto_adjust(flat_video, fake, n_frames=3, seed=0)
    seen = [f for call in fake.calls for f in call[0]]
    winner = apply_recipe(flat_video.frame(0), recipe)
    assert likelihood(winner) == pytest.approx(max(likelihood(f) for f in seen), abs=1e-9)


def test_winner_was_scored_by_the_predictor(flat_video):
    """The returned recipe comes from the grid: its adjusted frame is one the predictor was shown."""
    fake = _fake(_peak(150))
    recipe = auto_adjust(flat_video, fake, n_frames=3, seed=0)
    winner = apply_recipe(flat_video.frame(0), recipe)
    assert any(f.shape == winner.shape and np.array_equal(f, winner) for call in fake.calls for f in call[0])


def test_brightness_loving_and_darkness_loving_models_get_different_recipes(flat_video):
    bright = auto_adjust(flat_video, _fake(lambda f: f.mean() / 255), n_frames=3, seed=0)
    dark = auto_adjust(flat_video, _fake(lambda f: 1 - f.mean() / 255), n_frames=3, seed=0)
    assert apply_recipe(flat_video.frame(0), bright).mean() > apply_recipe(flat_video.frame(0), dark).mean()


@pytest.mark.parametrize("sign", [1, -1])
def test_result_stays_readable_when_the_model_rewards_extremes(gradient_video, sign):
    video, frame = gradient_video
    fake = _fake(lambda f: 0.5 + sign * (f.mean() / 255 - 0.5))
    out = apply_recipe(frame, auto_adjust(video, fake, n_frames=3, seed=0))
    clipped = float(np.mean((out == 0) | (out == 255)))
    assert out.std() >= 15 and clipped <= 0.25


def test_result_without_background_can_be_applied(flat_video):
    recipe = auto_adjust(flat_video, _fake(_peak(150)), seed=0)
    assert apply_recipe(flat_video.frame(0), recipe).shape[0] > 0  # motion view off: no ValueError


def test_accepts_a_background(flat_video):
    background = np.full((H, W), 90, np.uint8)
    recipe = auto_adjust(flat_video, _fake(_peak(150)), seed=0, background=background)
    assert apply_recipe(flat_video.frame(0), recipe, background).shape[0] > 0


def test_same_seed_gives_the_same_recipe(ramp_video):
    a = auto_adjust(ramp_video, _fake(lambda f: np.sin(f.mean())), n_frames=3, seed=7)
    b = auto_adjust(ramp_video, _fake(lambda f: np.sin(f.mean())), n_frames=3, seed=7)
    assert a == b


def test_same_seed_samples_the_same_frames(ramp_video):
    f1, f2 = _fake(_peak(150)), _fake(_peak(150))
    auto_adjust(ramp_video, f1, n_frames=3, seed=7)
    auto_adjust(ramp_video, f2, n_frames=3, seed=7)
    assert [[float(x.mean()) for x in c[0]] for c in f1.calls] == [[float(x.mean()) for x in c[0]] for c in f2.calls]


def test_every_recipe_is_scored_on_all_sampled_frames(ramp_video):
    """n_frames sampled frames per candidate: 3 frames cost exactly 3x one frame (grid and search are fixed)."""
    one, three = _fake(_peak(150)), _fake(_peak(150))
    auto_adjust(ramp_video, one, n_frames=1, seed=1)
    auto_adjust(ramp_video, three, n_frames=3, seed=1)
    assert _n_predicted(three) == 3 * _n_predicted(one)


def test_grid_is_small_enough_for_a_few_seconds_on_gpu(ramp_video):
    fake = _fake(_peak(150))
    auto_adjust(ramp_video, fake, n_frames=5, seed=1)
    assert 5 < _n_predicted(fake) <= MAX_FRAMES_PER_RUN  # more than one recipe is compared, but few


def test_more_frames_than_the_video_has(tmp_path):
    with open_video(write_avi(tmp_path / "short.avi", n=2, size=(W, H))) as video:
        assert isinstance(auto_adjust(video, _fake(_peak(150)), n_frames=5, seed=0), AdjustmentRecipe)


def test_does_not_modify_the_video_frames(flat_video):
    before = flat_video.frame(0).copy()
    auto_adjust(flat_video, _fake(_peak(150)), seed=0)
    assert np.array_equal(flat_video.frame(0), before)


# --- real model (skipped without the base package / a GPU) ----------------------------------------------------

def _replay_frame(base_package_dir):
    import cv2
    import pandas as pd

    index = pd.read_csv(base_package_dir / "replay" / "replay_index.csv").sort_values(["folder", "image"])
    row = next(index.head(1).itertuples())
    data = np.fromfile(str(base_package_dir / "replay" / "labeled-data" / row.folder / row.image), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    assert img is not None
    return img


@pytest.fixture
def gpu_predictor(base_info):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    from fintrack.core import Predictor

    return Predictor(base_info, "cuda")


def _mean_likelihood(predictor, frame):
    return float(np.mean(predictor.predict([frame])[0].pose.likelihood))


@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.slow
def test_real_model_returns_a_recipe_within_a_few_seconds(base_package_dir, gpu_predictor, tmp_path):
    """Ticket #8 criterion 3. Timing excludes model loading and CUDA warm-up. 10 s = 'a few seconds' with slack."""
    import time

    frame = _replay_frame(base_package_dir)
    gpu_predictor.predict([frame])  # warm-up
    with open_video(write_avi_frames(tmp_path / "real.avi", [frame] * 8)) as video:
        start = time.perf_counter()
        recipe = auto_adjust(video, gpu_predictor, seed=0)
        elapsed = time.perf_counter() - start
    assert isinstance(recipe, AdjustmentRecipe) and elapsed <= 10.0


@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.slow
def test_real_model_is_at_least_as_confident_on_a_dark_video_after_auto_adjust(base_package_dir, gpu_predictor, tmp_path):
    """A replay frame darkened to 25% reads worse; the auto-adjusted frame must not score below the dark one."""
    dark = (_replay_frame(base_package_dir) * 0.25).astype(np.uint8)
    with open_video(write_avi_frames(tmp_path / "dark.avi", [dark] * 8)) as video:
        recipe = auto_adjust(video, gpu_predictor, seed=0)
    adjusted = apply_recipe(dark, recipe)
    assert _mean_likelihood(gpu_predictor, adjusted) >= _mean_likelihood(gpu_predictor, dark) - 1e-6
