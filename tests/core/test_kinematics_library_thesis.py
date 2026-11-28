"""Acceptance tests for ticket #23 (kinematics library), task 2: library values equal the thesis code's, part of #16
(user stories 47-51, testing decision "Library equivalence").

The thesis formulas are re-implemented here from the thesis code (new_code/behavioral_analysis/kinematics_utils.py:
segmented_tail_angle, local_segment_angle, inter_segment_tail_angle, cumulative_tail_angle,
total_cumulative_tail_angle, tail_length, tail_position, compute_velocity) and the thesis text (Kinematics
Extraction). That code is outside the repo and is never imported. The thesis measures angles counter-clockwise in
image coordinates (y down, no flip); fintrack measures them counter-clockwise on screen, so fintrack angles and lateral
positions are the negatives of the thesis values. fintrack's phi is indexed by tail segment: phi_(i+1) = -thesis
phi(tail i), and phi_1 is segment 1 against v_inv.

Tolerances: atol 1e-9 for angles (deg) and D (the same formulas in float arithmetic, values below 360); rtol 1e-9 for
L; rtol 1e-9 with atol 1e-6 deg/s for velocities (values up to ~1e4 deg/s, and smooth's unwrap and re-wrap round
trips add float noise)."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from fintrack.core.kinematics import KEYPOINT_NAMES, VariableSet, library
from fintrack.core.kinematics.evaluate import evaluate
from kinematics_eval_helpers import chain_fish

ANGLE_TOL = 1e-9
L_RTOL = 1e-9
VEL_RTOL, VEL_ATOL = 1e-9, 1e-6
FPS = 800.0

SHAPES = {
    "straight": [0.0] * 9,
    "C": [10.0] * 9,
    "C-other-way": [-10.0] * 9,
    "S": [12.0] * 4 + [-12.0] * 5,
    "strong-C": [25.0] * 9,  # gamma wraps past 180 deg
}
POSES = [(shape, rot) for shape in SHAPES for rot in (0.0, 37.0)]
POSE_IDS = [f"{shape}-rot{rot:g}" for shape, rot in POSES]


# --- thesis formulas, on one frame's dict of points (thesis code names: sb, t1..t9, eyeL, eyeR) -------------------

def thesis_angle(u, v) -> float:
    """degrees(atan2(u_x v_y - u_y v_x, u . v)) in image coordinates, no y flip (thesis _signed_angle_ccw)."""
    return math.degrees(math.atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1]))


def _v_inv(p) -> np.ndarray:
    return -(0.5 * (p["eyeL"] + p["eyeR"]) - p["sb"])


def _t(p, k: int) -> np.ndarray:
    return p["sb"] if k == 0 else p[f"t{k}"]


def thesis_theta(p, k: int) -> float:
    return thesis_angle(_v_inv(p), _t(p, k) - p["sb"])


def thesis_gamma(p, k: int) -> float:
    """As the thesis code's local_segment_angle: the segment ending at tail k."""
    return thesis_angle(_v_inv(p), _t(p, k) - _t(p, k - 1))


def thesis_phi(p, k: int) -> float:
    """Joint at tail k, k = 1..8."""
    return thesis_angle(_t(p, k) - _t(p, k - 1), _t(p, k + 1) - _t(p, k))


def thesis_Phi(p, k: int) -> float:
    """The thesis code's cumulative_tail_angle: theta(tail 1) plus the inter-segment angles before tail k."""
    return thesis_theta(p, 1) + sum(thesis_phi(p, i) for i in range(1, k))


def thesis_Phi_tot(p) -> float:
    return sum(thesis_phi(p, i) for i in range(1, 9))


def thesis_L(p) -> float:
    return sum(float(np.linalg.norm(_t(p, k + 1) - _t(p, k))) for k in range(0, 9))


def thesis_D(p, k: int) -> float:
    v = _v_inv(p)
    v_hat = v / np.linalg.norm(v)
    perp = np.array([-v_hat[1], v_hat[0]])
    return float(np.dot(_t(p, k) - p["sb"], perp)) / thesis_L(p)


def thesis_velocity(x: np.ndarray) -> np.ndarray:
    """Thesis compute_velocity: centred 5-frame rolling mean (min_periods=1), then np.gradient with dt = 1/fps."""
    smoothed = pd.Series(x).rolling(5, center=True, min_periods=1).mean().to_numpy()
    return np.gradient(smoothed, 1.0 / FPS)


# --- helpers ------------------------------------------------------------------------------------------------------

_THESIS_NAMES = {"p_eyeL": "eyeL", "p_eyeR": "eyeR", "p_sb": "sb", **{f"p_t{k}": f"t{k}" for k in range(1, 10)}}


def _frame_points(track, frame: int) -> dict[str, np.ndarray]:
    return {_THESIS_NAMES[n]: np.array(track.xy[frame, KEYPOINT_NAMES.index(n)], dtype=float) for n in KEYPOINT_NAMES}


def _pose(shape: str, rot: float):
    return chain_fish(SHAPES[shape], rotate_deg=rot, T=1)


def _evaluate_titles(track, *titles: str):
    """Evaluate the named library entries' definitions (deduplicated by text) on top of the default frame."""
    by_title = {e.title: e for e in library()}
    seen: dict[str, object] = {}
    for title in titles:
        for d in by_title[title].definitions:
            seen.setdefault(d.text, d)
    return evaluate(VariableSet(VariableSet.default().definitions + tuple(seen.values())), track, FPS).traces


@lru_cache(maxsize=None)
def _pose_traces(shape: str, rot: float, *titles: str) -> dict:
    return _evaluate_titles(_pose(shape, rot), *titles)


def _pose_and_points(shape: str, rot: float):
    return _frame_points(_pose(shape, rot), 0)


def _got(traces: dict, names) -> np.ndarray:
    return np.array([traces[n][0] for n in names])


# --- per-frame values ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("shape", "rot"), POSES, ids=POSE_IDS)
def test_theta_matches_thesis(shape, rot):
    p = _pose_and_points(shape, rot)
    got = _got(_pose_traces(shape, rot, "Segmented tail angle"), [f"theta_{i}" for i in range(1, 10)])
    expected = np.array([-thesis_theta(p, i) for i in range(1, 10)])
    np.testing.assert_allclose(got, expected, rtol=0, atol=ANGLE_TOL)


@pytest.mark.parametrize(("shape", "rot"), POSES, ids=POSE_IDS)
def test_gamma_matches_thesis(shape, rot):
    p = _pose_and_points(shape, rot)
    got = _got(_pose_traces(shape, rot, "Local segment angle"), [f"gamma_{i}" for i in range(1, 10)])
    expected = np.array([-thesis_gamma(p, i) for i in range(1, 10)])
    np.testing.assert_allclose(got, expected, rtol=0, atol=ANGLE_TOL)


@pytest.mark.parametrize(("shape", "rot"), POSES, ids=POSE_IDS)
def test_phi_matches_thesis_shifted(shape, rot):
    p = _pose_and_points(shape, rot)
    got = _got(_pose_traces(shape, rot, "Inter-segment angle"), [f"phi_{i}" for i in range(1, 10)])
    expected = np.array([-thesis_theta(p, 1)] + [-thesis_phi(p, i) for i in range(1, 9)])
    np.testing.assert_allclose(got, expected, rtol=0, atol=ANGLE_TOL)


@pytest.mark.parametrize(("shape", "rot"), POSES, ids=POSE_IDS)
def test_Phi_matches_thesis_code(shape, rot):
    p = _pose_and_points(shape, rot)
    got = _got(_pose_traces(shape, rot, "Cumulative tail angle"), [f"Phi_{k}" for k in range(1, 10)])
    expected = np.array([-thesis_Phi(p, k) for k in range(1, 10)])
    np.testing.assert_allclose(got, expected, rtol=0, atol=ANGLE_TOL)


@pytest.mark.parametrize(("shape", "rot"), POSES, ids=POSE_IDS)
def test_Phi_tot_matches_thesis(shape, rot):
    p = _pose_and_points(shape, rot)
    got = _pose_traces(shape, rot, "Total cumulative tail angle")["Phi_tot"][0]
    np.testing.assert_allclose(got, -thesis_Phi_tot(p), rtol=0, atol=ANGLE_TOL)


@pytest.mark.parametrize(("shape", "rot"), POSES, ids=POSE_IDS)
def test_L_matches_thesis(shape, rot):
    p = _pose_and_points(shape, rot)
    got = _pose_traces(shape, rot, "Tail length")["L"][0]
    np.testing.assert_allclose(got, thesis_L(p), rtol=L_RTOL, atol=0)


@pytest.mark.parametrize(("shape", "rot"), POSES, ids=POSE_IDS)
def test_D_matches_thesis(shape, rot):
    p = _pose_and_points(shape, rot)
    got = _got(_pose_traces(shape, rot, "Lateral tail position"), [f"D_{i}" for i in range(1, 10)])
    expected = np.array([-thesis_D(p, i) for i in range(1, 10)])
    np.testing.assert_allclose(got, expected, rtol=0, atol=ANGLE_TOL)


GROUP_TITLES = (
    "Mid-tail segmented tail angle", "Distal-tail segmented tail angle", "Mid-tail local segment angle",
    "Distal-tail local segment angle", "Mid-tail inter-segment angle", "Distal-tail inter-segment angle",
)
GROUP_NAMES = ("theta_mid", "theta_distal", "gamma_mid", "gamma_distal", "phi_mid", "phi_distal")


def _thesis_groups(p) -> np.ndarray:
    """Mid = tail4..6, distal = tail7..9; fintrack phi_k is the thesis phi(tail k-1)."""
    mid, distal = range(4, 7), range(7, 10)
    return np.array([
        -np.mean([thesis_theta(p, k) for k in mid]),
        -np.mean([thesis_theta(p, k) for k in distal]),
        -np.mean([thesis_gamma(p, k) for k in mid]),
        -np.mean([thesis_gamma(p, k) for k in distal]),
        -np.mean([thesis_phi(p, k - 1) for k in mid]),
        -np.mean([thesis_phi(p, k - 1) for k in distal]),
    ])


@pytest.mark.parametrize(("shape", "rot"), POSES, ids=POSE_IDS)
def test_groups_match_thesis(shape, rot):
    p = _pose_and_points(shape, rot)
    got = _got(_pose_traces(shape, rot, *GROUP_TITLES), GROUP_NAMES)
    np.testing.assert_allclose(got, _thesis_groups(p), rtol=0, atol=ANGLE_TOL)


@pytest.mark.parametrize(("shape", "rot"), POSES, ids=POSE_IDS)
def test_Phi_equals_gamma_wrapped(shape, rot):
    traces = _pose_traces(shape, rot, "Cumulative tail angle", "Local segment angle")
    Phi = _got(traces, [f"Phi_{i}" for i in range(1, 10)])
    gamma = _got(traces, [f"gamma_{i}" for i in range(1, 10)])
    diff = np.mod(Phi - gamma + 180.0, 360.0) - 180.0  # equal modulo 360, robust at the +-180 boundary
    np.testing.assert_allclose(diff, 0.0, rtol=0, atol=ANGLE_TOL)


# --- velocities ---------------------------------------------------------------------------------------------------

T_MOVING = 30


def _moving_fish():
    """Every segment turns by 10 sin(2 pi t / 15) degrees at frame t."""
    t = np.arange(T_MOVING)
    turns = np.repeat((10.0 * np.sin(2 * np.pi * t / 15.0))[:, None], 9, axis=1)
    return chain_fish(turns, T=T_MOVING)


def _thesis_series(track, f) -> np.ndarray:
    return np.array([f(_frame_points(track, t)) for t in range(T_MOVING)])


# fintrack d-variable, its library entry, and the thesis series it maps to (same mapping as the value tests).
VELOCITY_CASES = {
    "dtheta_6": ("Angular velocity of segmented tail angle", lambda p: thesis_theta(p, 6)),
    "dgamma_6": ("Angular velocity of local segment angle", lambda p: thesis_gamma(p, 6)),
    "dphi_6": ("Angular velocity of inter-segment angle", lambda p: thesis_phi(p, 5)),
    "dPhi_6": ("Angular velocity of cumulative tail angle", lambda p: thesis_Phi(p, 6)),
    "dPhi_tot": ("Angular velocity of total cumulative tail angle", thesis_Phi_tot),
    "dtheta_mid": ("Angular velocity of mid-tail segmented tail angle",
                   lambda p: float(np.mean([thesis_theta(p, k) for k in range(4, 7)]))),
}


@pytest.mark.parametrize("name", list(VELOCITY_CASES))
def test_velocities_match_thesis(name):
    title, thesis_x = VELOCITY_CASES[name]
    track = _moving_fish()
    got = _evaluate_titles(track, title)[name]
    expected = -thesis_velocity(_thesis_series(track, thesis_x))
    np.testing.assert_allclose(got, expected, rtol=VEL_RTOL, atol=VEL_ATOL)
