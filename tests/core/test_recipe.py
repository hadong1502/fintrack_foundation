"""Acceptance tests for adjustment recipes (ticket #4; #1 user stories 19-21, 24-26).

Expected values are hand-computed from the formulas in the ticket. All arrays are built in memory, so
comparisons are exact; the one video test goes through lossless FFV1 and the 95th percentile of a pixel that is
dark in at most 1 of 20 frames is exactly 200.
"""

from __future__ import annotations

import numpy as np
import pytest
from synthetic import write_avi_frames

from fintrack.core import AdjustmentRecipe, apply_recipe, compute_background, crop_offset, open_video

H, W = 48, 64


def _uniform(value, shape=(H, W)):
    return np.full(shape, value, np.uint8)


def _frame_with_block(row, col, size=4, base=200, dark=20):
    frame = _uniform(base)
    frame[row:row + size, col:col + size] = dark
    return frame


def _ramp():
    return np.tile(np.linspace(100, 115, W), (H, 1)).astype(np.uint8)


def _moving_block_frames(n=20):
    # Block k sits at a different, non-overlapping spot: cols 4*(k%16), rows 8*(k//16).
    return [_frame_with_block(8 * (k // 16), 4 * (k % 16)) for k in range(n)]


def test_identity_returns_same_values():
    frame = np.random.default_rng(0).integers(0, 256, (H, W), dtype=np.uint8)
    out = apply_recipe(frame, AdjustmentRecipe())
    assert np.array_equal(out, frame) and out.dtype == np.uint8


def test_contrast_and_brightness():
    out = apply_recipe(_uniform(100), AdjustmentRecipe(contrast=1.5, brightness=10))
    assert np.all(out == 96)  # (100-127.5)*1.5+127.5+10 = 96.25


def test_brightness_clips_at_255():
    assert np.all(apply_recipe(_uniform(200), AdjustmentRecipe(brightness=100)) == 255)


def test_contrast_clips_at_0():
    assert np.all(apply_recipe(_uniform(10), AdjustmentRecipe(contrast=5)) == 0)  # -460 before clipping


def test_gamma():
    assert np.all(apply_recipe(_uniform(64), AdjustmentRecipe(gamma=2)) == 128)  # 255*(64/255)**0.5 = 127.75


def test_invert():
    assert np.all(apply_recipe(_uniform(64), AdjustmentRecipe(invert=True)) == 191)


def test_clahe_increases_local_contrast():
    frame = _ramp()
    assert apply_recipe(frame, AdjustmentRecipe(clahe=4)).std() > frame.std()


def test_clahe_zero_is_off():
    frame = _ramp()
    assert np.array_equal(apply_recipe(frame, AdjustmentRecipe(clahe=0)), frame)


def test_order_contrast_before_invert():
    out = apply_recipe(_uniform(100), AdjustmentRecipe(contrast=1.5, brightness=10, invert=True))
    assert np.all(out == 159)  # 255 - 96


def test_motion_view_removes_static_background():
    frame = _frame_with_block(10, 20)
    expected = np.zeros((H, W), np.uint8)
    expected[10:14, 20:24] = 180
    out = apply_recipe(frame, AdjustmentRecipe(motion_view=True), background=_uniform(200))
    assert np.array_equal(out, expected)


def test_motion_view_without_background_raises():
    with pytest.raises(ValueError):
        apply_recipe(_uniform(100), AdjustmentRecipe(motion_view=True))


def test_motion_view_background_shape_mismatch_raises():
    with pytest.raises(ValueError):
        apply_recipe(_uniform(100), AdjustmentRecipe(motion_view=True), background=_uniform(200, (H, W + 1)))


def test_crop_shape():
    assert apply_recipe(_uniform(100), AdjustmentRecipe(crop=(10, 5, 20, 30))).shape == (30, 20)


def test_crop_content():
    rows, cols = np.indices((H, W))
    frame = ((rows + cols) % 256).astype(np.uint8)
    out = apply_recipe(frame, AdjustmentRecipe(crop=(10, 5, 20, 30)))
    assert out[0, 0] == 15 and np.array_equal(out, frame[5:35, 10:30])


def test_crop_clipped_at_edge():
    assert apply_recipe(_uniform(100), AdjustmentRecipe(crop=(50, 40, 100, 100))).shape == (8, 14)


@pytest.mark.parametrize("crop", [(64, 0, 5, 5), (0, 48, 5, 5), (-1, 0, 5, 5), (0, 0, 0, 5)])
def test_crop_outside_frame_raises(crop):
    with pytest.raises(ValueError):
        apply_recipe(_uniform(100), AdjustmentRecipe(crop=crop))


def test_motion_view_then_crop():
    frame = _frame_with_block(10, 20)
    out = apply_recipe(frame, AdjustmentRecipe(motion_view=True, crop=(20, 10, 4, 4)), background=_uniform(200))
    assert np.all(out == 180)


def test_crop_offset():
    assert crop_offset(AdjustmentRecipe(crop=(10, 5, 20, 30))) == (10, 5)


def test_crop_offset_without_crop_is_origin():
    assert crop_offset(AdjustmentRecipe()) == (0, 0)


def test_apply_recipe_does_not_modify_input():
    frame = np.random.default_rng(1).integers(0, 256, (H, W), dtype=np.uint8)
    before = frame.copy()
    frame.flags.writeable = False  # VideoSource hands out read-only frames
    apply_recipe(frame, AdjustmentRecipe(contrast=1.3, brightness=5, gamma=1.4, clahe=2, invert=True))
    assert np.array_equal(frame, before)


def test_compute_background_is_95th_percentile(tmp_path):
    path = write_avi_frames(tmp_path / "blocks.avi", _moving_block_frames())
    with open_video(path) as video:
        background = compute_background(video)
    assert np.all(background == 200)  # each pixel is dark in at most 1 of 20 frames


def test_compute_background_dtype_and_shape(tmp_path):
    path = write_avi_frames(tmp_path / "blocks.avi", _moving_block_frames())
    with open_video(path) as video:
        background = compute_background(video)
    assert (background.dtype, background.shape) == (np.uint8, (H, W))
