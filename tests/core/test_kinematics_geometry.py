"""Acceptance tests for ticket #21 task 3 (highlight geometry and the example pose), part of #16: the geometry
items the sketch draws for a formula (#16 user stories 53-57) and the example pose. Straight fish: p_sb (100, 100),
v_inv = (0, 20) starting at p_sb. bent_fish(30.0): p_t6 = (105, 100 + 50 + 10 cos 30 deg).
Tolerance: np.allclose defaults (rtol 1e-5, atol 1e-8); equal_nan so missing frames compare equal. Expected values
are worked by hand from the geometry, not from running code."""

from __future__ import annotations

import math

import numpy as np
from kinematics_eval_helpers import FAMILY, bent_fish, straight_fish, vs

from fintrack.core.kinematics import KEYPOINT_NAMES, evaluate, example_pose


def _has(items, kind, xy, label=None):
    return any(
        it.kind == kind
        and it.xy.shape == np.shape(xy)
        and np.allclose(it.xy, xy, equal_nan=True)
        and (label is None or it.label == label)
        for it in items
    )


def test_angle_geometry_lists_both_vectors_with_start_points():
    # #16 user story 53: an angle shows both vectors from their start points, the angle, and the points used.
    tr = bent_fish(30.0)
    T = len(tr.frames)
    sb, t6 = tr.xy[:, 2], tr.xy[:, KEYPOINT_NAMES.index("p_t6")]
    items = evaluate(vs("a = angle(v_inv, p_t6 - p_sb)"), tr, 100.0).geometry["a"]
    v_inv_end = sb + np.array([0.0, 20.0])
    assert _has(items, "vector", np.stack([sb, v_inv_end], 1), "v_inv")
    assert _has(items, "vector", np.stack([sb, t6], 1), "p_t6 - p_sb")
    assert _has(items, "angle", np.stack([sb, v_inv_end, t6], 1), "a")
    assert _has(items, "point", t6[:, None], "p_t6") and _has(items, "point", sb[:, None], "p_sb")
    assert all(it.xy.shape == (T, {"point": 1, "angle": 3}.get(it.kind, 2), 2) for it in items)


def test_dist_and_lateral_geometry_include_perpendicular_foot():
    # #16 user story 54: dist/lateral to an axis show the axis and the perpendicular projection (point -> foot).
    tr = bent_fish(30.0)
    sb, t6 = tr.xy[:, 2], tr.xy[:, KEYPOINT_NAMES.index("p_t6")]
    ev = evaluate(vs("d = dist(p_t6, v_inv)", "l = lateral(p_t6, v_inv)"), tr, 100.0)
    foot = np.stack([np.full(len(sb), 100.0), t6[:, 1]], 1)
    for col in ("d", "l"):
        assert _has(ev.geometry[col], "projection", np.stack([t6, foot], 1), col)
        assert _has(ev.geometry[col], "axis", np.stack([sb, sb + [0.0, 20.0]], 1), "v_inv")


def test_geometry_includes_referenced_definitions():
    # #16 user story 55: a column referring to another column carries that column's items (same objects).
    tr = straight_fish()
    sb = tr.xy[:, 2]
    ev = evaluate(vs("a = angle(v_inv, p_t6 - p_sb)", "b = 2 * a"), tr, 100.0)
    assert len(ev.geometry["a"]) > 0
    assert all(any(it is jt for jt in ev.geometry["b"]) for it in ev.geometry["a"])
    assert _has(ev.geometry["v_inv"], "vector", np.stack([sb, sb + [0.0, 20.0]], 1), "v_inv")
    assert _has(ev.geometry["v_inv"], "vector", np.stack([sb, sb + [0.0, -20.0]], 1), "v_ref")
    assert _has(ev.geometry["origin"], "point", sb[:, None], "origin")


def test_family_member_geometry():
    # #16 user story 56: each family member has its own geometry (keypoint named by index, angle labelled by column).
    ev = evaluate(vs(FAMILY), straight_fish(), 100.0)
    assert any(it.kind == "point" and it.label == "p_t6" for it in ev.geometry["theta_6"])
    assert any(it.kind == "angle" and it.label == "theta_6" for it in ev.geometry["theta_6"])
    assert any(it.kind == "point" and it.label == "p_t3" for it in ev.geometry["theta_3"])


def test_geometry_frames_selects_frames():
    # #16 user story 57: the sketch asks for chosen frames; rows follow the request order, NaN if not in the track.
    tr = straight_fish(T=5)
    tr.xy[:, 2, 0] += np.arange(5)  # p_sb x moves by 1 px per frame
    ev = evaluate(vs("a = angle(v_inv, p_t6 - p_sb)"), tr, 100.0, geometry_frames=(3, 1, 99))
    pt = next((it for it in ev.geometry["a"] if it.label == "p_sb"), None)
    assert pt is not None
    assert pt.xy.shape == (3, 1, 2) and pt.xy[0, 0, 0] == 103.0 and pt.xy[1, 0, 0] == 101.0
    assert np.isnan(pt.xy[2]).all()
    none = evaluate(vs("a = angle(v_inv, p_t6 - p_sb)"), tr, 100.0, geometry_frames=())
    assert none.geometry == {} and np.array_equal(none.traces["a"], ev.traces["a"])


def test_geometry_for_missing_points_is_missing():
    # #16 user story 53: a frame with a missing keypoint has missing geometry (NaN), never a made-up position.
    tr = straight_fish()
    tr.xy[2, KEYPOINT_NAMES.index("p_t6")] = np.nan
    items = evaluate(vs("a = angle(v_inv, p_t6 - p_sb)"), tr, 100.0).geometry["a"]
    ang = next((it for it in items if it.kind == "angle"), None)
    assert ang is not None
    assert np.isnan(ang.xy[2, 2]).all()


def test_example_pose_is_a_bent_fish():
    # #16 user story 57: the sketch's example pose is one finite frame of a fish bending counter-clockwise on screen.
    tr = example_pose()
    assert np.array_equal(tr.frames, [0]) and tr.xy.shape == (1, 12, 2) and np.isfinite(tr.xy).all()
    assert np.all(tr.likelihood == 1.0)
    eyeL, eyeR, sb = tr.xy[0, 0], tr.xy[0, 1], tr.xy[0, 2]
    assert math.isclose(sb[0] - eyeL[0], eyeR[0] - sb[0]) and eyeL[1] == eyeR[1] < sb[1]  # v_ref points up
    ev = evaluate(vs(FAMILY, "seg[i] = dist(p_t[i-1], p_t[i]) for i = 1..9"), tr, 100.0)
    segs = [ev.traces[f"seg_{i}"][0] for i in range(1, 10)]
    assert np.allclose(segs, segs[0])
    th = [ev.traces[f"theta_{i}"][0] for i in range(1, 10)]
    assert all(a < b for a, b in zip(th, th[1:])) and 20.0 <= th[-1] <= 90.0 and th[0] > 0
