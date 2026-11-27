"""Fix-round test for ticket #23 task 2: D_i divides by this pose's own tail length L, not a constant.
chain_fish always gives nine 10 px segments (L = 90), so here p_t9 is moved further along its segment (L = 110).
Thesis formulas are re-implemented as in test_kinematics_library_thesis.py (angles/positions counter-clockwise in image
coordinates; fintrack's D is the negative). Tolerances: atol 1e-9 for D, rtol 1e-9 for L (same formulas, float math)."""

from __future__ import annotations

import numpy as np

from fintrack.core.kinematics import KEYPOINT_NAMES
from kinematics_eval_helpers import chain_fish
from test_kinematics_library_thesis import (
    ANGLE_TOL,
    L_RTOL,
    _evaluate_titles,
    _frame_points,
    thesis_D,
    thesis_L,
)


def _long_tail_pose(rot: float):
    track = chain_fish([10.0] * 9, rotate_deg=rot, T=1)
    i8, i9 = KEYPOINT_NAMES.index("p_t8"), KEYPOINT_NAMES.index("p_t9")
    step = track.xy[0, i9] - track.xy[0, i8]
    track.xy[0, i9] = track.xy[0, i8] + 3.0 * step  # last segment 30 px: L = 110
    return track


def test_D_and_L_use_the_poses_own_tail_length():
    for rot in (0.0, 37.0):
        track = _long_tail_pose(rot)
        p = _frame_points(track, 0)
        assert abs(thesis_L(p) - 110.0) < 1e-9
        traces = _evaluate_titles(track, "Tail length L", "Lateral tail position D_i")
        np.testing.assert_allclose(traces["L"][0], thesis_L(p), rtol=L_RTOL, atol=0)
        got = np.array([traces[f"D_{i}"][0] for i in range(1, 10)])
        expected = np.array([-thesis_D(p, i) for i in range(1, 10)])
        np.testing.assert_allclose(got, expected, rtol=0, atol=ANGLE_TOL)
