"""Inner-loop tests for evaluate (ticket #21 task 1): edge cases the acceptance tests do not pin."""

from __future__ import annotations

import warnings

import numpy as np
from kinematics_eval_helpers import straight_fish, vs

from fintrack.core.kinematics import ValueType, evaluate


def test_vector_start_points_follow_the_rulings():
    rows = (
        "a = along(p_t6, -v_inv)",  # -v keeps v's start (p_sb); axis points up, p_t6 is 60 px below
        "b = lateral(p_t6, at(perp(v_inv), p_t6 + v_ref))",  # at() starts at (100, 140), axis points right
        "c = along(p_sb, p_t2 - p_t1)",  # p - q starts at q = p_t1; p_sb is 10 px above it
    )
    ev = evaluate(vs(*rows), straight_fish(), 100.0)
    assert np.allclose(ev.traces["a"], -60.0)
    assert np.allclose(ev.traces["b"], -20.0)
    assert np.allclose(ev.traces["c"], -10.0)


def test_constant_rows_are_numbers_and_mix_per_frame():
    ev = evaluate(vs("k = 2 * 3", "t = len(v_ref) * k"), straight_fish(), 100.0)
    assert ev.value_types["k"] is ValueType.NUMBER
    assert np.array_equal(ev.traces["t"], np.full(5, 120.0))


def test_short_tracks_do_not_warn_or_raise():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for T in (0, 1):
            ev = evaluate(vs("a = angle(v_inv, p_t[3] - p_sb)", "m = mean(a, a)"), straight_fish(T), 100.0)
            assert ev.traces["a"].shape == (T,)


def test_point_minus_vector_moves_against_the_vector():
    ev = evaluate(vs("d = dist(p_t6 - v_inv, p_sb)"), straight_fish(), 100.0)
    assert np.allclose(ev.traces["d"], 40.0)


def test_sum_and_mean_mix_constants_and_per_frame_values():
    ev = evaluate(vs("r = len(v_ref) / len(v_inv)", "k = 2", "m = mean(r, 1)", "s = sum(k, r)"), straight_fish(), 100.0)
    assert np.array_equal(ev.traces["m"], np.full(5, 1.0))
    assert np.array_equal(ev.traces["s"], np.full(5, 3.0))


def test_smooth_of_points_and_vectors_smooths_each_coordinate():
    ev = evaluate(vs("s = len(smooth(p_t6 - p_sb, 3))", "m = len(p_t6 - p_sb)"), straight_fish(), 100.0)
    assert np.allclose(ev.traces["s"], ev.traces["m"])  # a constant track is unchanged by smoothing


def test_tabsmax_keeps_sign_and_first_on_tie():
    from kinematics_eval_helpers import ramp_track

    ev = evaluate(vs("x = along(p_t6, v_inv)", "pk = tabsmax(x - 60)"), ramp_track(np.array([3.0, -3.0, 1.0])), 100.0)
    assert ev.summaries["pk"] == 3.0
    ev = evaluate(vs("x = along(p_t6, v_inv)", "pk = tabsmax(x - 60)"), ramp_track(np.array([1.0, -3.0, 3.0])), 100.0)
    assert ev.summaries["pk"] == -3.0


def test_geometry_does_not_share_memory_with_the_track():
    tr = straight_fish()
    for frames in (None, (0, 1)):
        items = evaluate(vs("a = angle(v_inv, p_t6 - p_sb)"), tr, 100.0, geometry_frames=frames).geometry["a"]
        assert items and all(not np.shares_memory(it.xy, tr.xy) for it in items)


def test_geometry_of_numbers_summaries_and_time_functions_carries_argument_items_once():
    ev = evaluate(vs("a = angle(v_inv, p_t6 - p_sb)", "s = tmax(smooth(a, 3)) + 1"), straight_fish(), 100.0)
    assert [it.label for it in ev.geometry["s"]] == [it.label for it in ev.geometry["a"]]
    assert all(any(it is jt for jt in ev.geometry["s"]) for it in ev.geometry["a"])


def test_point_node_labelled_with_source_text_and_p_t0_is_p_sb():
    items = evaluate(vs("d = dist(mid(p_t[0], p_t3), p_t6)"), straight_fish(), 100.0).geometry["d"]
    assert {it.label for it in items if it.kind == "point"} == {"p_sb", "p_t3", "mid(p_t[0], p_t3)", "p_t6"}
    assert [it.kind for it in items if it.kind == "vector"] == ["vector"]


def test_zero_length_axis_gives_missing_projection():
    items = evaluate(vs("l = lateral(p_t6, p_sb - p_sb)"), straight_fish(), 100.0).geometry["l"]
    assert np.isnan(next(it for it in items if it.kind == "projection").xy[:, 1]).all()
