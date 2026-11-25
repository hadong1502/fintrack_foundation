"""Score-map decoding and tail-chain search (ticket #6, Task 1) on synthetic 40x40 maps, stride 8."""

from __future__ import annotations

import numpy as np
import pytest

from fintrack.core import KEYPOINTS, ScoreMaps, global_decode, tail_chain_search

SIZE = 40
STRIDE = 8.0

# Truth cells (row, col): eye_left, eye_right, swimbladder, tail1..tail9 (spec #6 geometry).
TRUTH = [(10, 8), (14, 8), (12, 12)] + [(12, 12 + 2 * k) for k in range(1, 10)]
TAIL9 = KEYPOINTS.index("tail9")
TAIL1 = KEYPOINTS.index("tail1")


def blob(row: int, col: int, value: float) -> np.ndarray:
    """Gaussian blob value * exp(-d^2/2), d in cells."""
    rr, cc = np.mgrid[0:SIZE, 0:SIZE]
    return value * np.exp(-((rr - row) ** 2 + (cc - col) ** 2) / 2.0)


def truth_maps(peak: float = 0.9) -> np.ndarray:
    return np.stack([blob(r, c, peak) for r, c in TRUTH])


def make(heatmaps: np.ndarray, locref: np.ndarray | None = None, offset=(0.0, 0.0)) -> ScoreMaps:
    return ScoreMaps(heatmaps=heatmaps, stride=STRIDE, locref=locref, offset=offset)


def cell_px(row: int, col: int) -> tuple[float, float]:
    return (col * STRIDE + STRIDE / 2, row * STRIDE + STRIDE / 2)


def single_peak_maps() -> np.ndarray:
    hm = np.zeros((12, SIZE, SIZE))
    hm[0, 3, 5] = 0.9
    return hm


def false_peak_maps() -> np.ndarray:
    """tail9's true peak is 0.6 at (12, 30); a stronger 1.0 distractor sits at (30, 30)."""
    hm = truth_maps()
    hm[TAIL9] = np.maximum(blob(12, 30, 0.6), blob(30, 30, 1.0))
    return hm


def test_global_decode_cell_to_pixel():
    locref = np.zeros((12, SIZE, SIZE, 2))
    locref[0, 3, 5] = (1.5, -2.0)
    pose = global_decode(make(single_peak_maps(), locref, offset=(100.0, 50.0)))
    assert pose.xy[0] == pytest.approx((145.5, 76.0), abs=1e-6)  # 5*8+4+1.5+100, 3*8+4-2+50


def test_global_decode_likelihood_is_peak_value():
    locref = np.zeros((12, SIZE, SIZE, 2))
    locref[0, 3, 5] = (1.5, -2.0)
    pose = global_decode(make(single_peak_maps(), locref, offset=(100.0, 50.0)))
    assert pose.likelihood[0] == pytest.approx(0.9, abs=1e-6)


def test_global_decode_without_locref():
    pose = global_decode(make(single_peak_maps(), None, offset=(0.0, 0.0)))
    assert pose.xy[0] == pytest.approx((44.0, 28.0), abs=1e-6)


def test_tail_chain_matches_truth_without_distractors():
    pose = tail_chain_search(make(truth_maps()))
    expected = np.array([cell_px(r, c) for r, c in TRUTH])
    assert np.abs(pose.xy - expected).max() < 1e-6


def test_distant_stronger_false_peak_not_chosen():
    pose = tail_chain_search(make(false_peak_maps()))
    assert pose.xy[TAIL9] == pytest.approx((244.0, 100.0), abs=1e-6)


def test_distant_false_peak_keeps_true_likelihood():
    pose = tail_chain_search(make(false_peak_maps()))
    assert pose.likelihood[TAIL9] == pytest.approx(0.6, abs=1e-6)


def test_global_decode_takes_the_false_peak():
    pose = global_decode(make(false_peak_maps()))
    assert pose.xy[TAIL9] == pytest.approx((244.0, 244.0), abs=1e-6)


def test_eyes_and_swimbladder_are_global_best():
    sm = make(false_peak_maps())
    chain, glob = tail_chain_search(sm), global_decode(sm)
    assert np.array_equal(chain.xy[:3], glob.xy[:3])


def test_offset_added_to_every_keypoint():
    base = tail_chain_search(make(truth_maps()))
    shifted = tail_chain_search(make(truth_maps(), offset=(7.0, 11.0)))
    assert np.abs((shifted.xy - base.xy) - np.array([7.0, 11.0])).max() < 1e-6


def test_flat_scoremaps_give_finite_pose():
    pose = tail_chain_search(make(np.zeros((12, SIZE, SIZE))))
    assert np.isfinite(pose.xy).all()


def test_flat_scoremaps_give_zero_likelihood():
    pose = tail_chain_search(make(np.zeros((12, SIZE, SIZE))))
    assert (pose.likelihood == 0).all()


def test_min_radius_used_for_tiny_head():
    # Head length 0: radius = max(0, 2 cells) = 16 px; tail1 uses twice that (32 px).
    hm = np.zeros((12, SIZE, SIZE))
    for k in range(3):
        hm[k] = blob(12, 12, 0.9)
    hm[TAIL1] = np.maximum(blob(12, 14, 0.6), blob(12, 30, 1.0))
    pose = tail_chain_search(make(hm))
    assert pose.xy[TAIL1] == pytest.approx((116.0, 100.0), abs=1e-6)


def test_returns_pose_with_12_keypoints():
    pose = tail_chain_search(make(truth_maps()))
    assert pose.xy.shape == (12, 2)


def test_returns_likelihood_for_12_keypoints():
    pose = tail_chain_search(make(truth_maps()))
    assert pose.likelihood.shape == (12,)


def test_nan_heatmap_cell_is_not_chosen_over_valid_peak():
    hm = truth_maps()
    hm[0, 10, 8] = np.nan  # the eye_left peak cell is corrupt
    for decode in (global_decode, tail_chain_search):
        pose = decode(make(hm))
        assert np.isfinite(pose.likelihood).all() and np.isfinite(pose.xy).all()
        assert pose.likelihood[0] == pytest.approx(truth_maps()[0, 10, 9])
        # one of the peak's valid neighbours (all equal), not the corrupt cell and not (0, 0)
        assert np.linalg.norm(pose.xy[0] - [8 * STRIDE + STRIDE / 2, 10 * STRIDE + STRIDE / 2]) == pytest.approx(STRIDE)


def test_nan_locref_at_chosen_cell_keeps_cell_centre_plus_offset():
    hm = truth_maps()
    loc = np.zeros(hm.shape + (2,))
    loc[0, 10, 8] = np.nan
    for decode in (global_decode, tail_chain_search):
        pose = decode(make(hm, loc, offset=(3.0, 5.0)))
        assert np.isfinite(pose.xy).all()
        np.testing.assert_allclose(pose.xy[0], [8 * STRIDE + STRIDE / 2 + 3.0, 10 * STRIDE + STRIDE / 2 + 5.0])
