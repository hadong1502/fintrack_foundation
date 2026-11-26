"""Acceptance tests for the fine-tune plan, held-out split and error measure (ticket #13 task 1; #1 fine-tuning).

Only approved labels train or test a model; `max(min_test_frames, round(test_fraction * N))` of them (10%, at least
5) are held out and never enter training. The plan reports counts, epochs and a time estimate before any work starts.
Shared builders live in tests/finetune_fakes.py (fake DeepLabCut project: 6 frames, train indices 0, 2, 3, 5).
"""

from __future__ import annotations

import numpy as np
import pytest
from finetune_fakes import fake_dlc_project, labeled_project, make_library

from fintrack.core import (
    FIXED_OVERHEAD_S,
    KEYPOINTS,
    SECONDS_PER_IMAGE,
    FineTunePlan,
    FineTuneSettings,
    ModelError,
    Pose,
    heldout_split,
    mean_pixel_error,
    plan_fine_tune,
)


def _plan(project, library, **kw):
    settings = FineTuneSettings(name=kw.pop("name", "child"), **kw)
    return plan_fine_tune(project, library.get("base"), library, settings)


# -- heldout_split ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n, n_test", [(20, 5), (100, 10), (6, 5)])  # max(5, round(0.1 N)): 2 -> 5, 10, 0.6 -> 5
def test_heldout_split_sizes(n, n_test):
    train, test = heldout_split([("a", i) for i in range(n)], 0.10, 5)
    assert (len(test), len(train)) == (n_test, n - n_test)


def test_heldout_split_with_too_few_keys_raises():
    with pytest.raises(ValueError):
        heldout_split([("a", i) for i in range(5)], 0.10, 5)  # needs min_test_frames + 1 = 6


def test_heldout_split_deterministic_and_disjoint():
    keys = [("a", i) for i in range(30)] + [("b", i) for i in range(10)]
    first, second = heldout_split(keys, 0.10, 5), heldout_split(list(reversed(keys)), 0.10, 5)
    assert first == second  # keys are sorted before sampling: input order does not matter


def test_heldout_split_train_and_test_are_disjoint():
    keys = [("a", i) for i in range(30)]
    train, test = heldout_split(keys, 0.10, 5)
    assert set(train).isdisjoint(test)


def test_heldout_split_covers_every_key_once():
    keys = [("a", i) for i in range(30)]
    train, test = heldout_split(keys, 0.10, 5)
    assert sorted(train + test) == sorted(keys)


# -- plan_fine_tune ---------------------------------------------------------------------------------------------
def test_plan_counts_replay(tmp_path):
    project, _ = labeled_project(tmp_path, counts=(12,))
    plan = _plan(project, make_library(tmp_path))
    assert (plan.n_approved, plan.n_test, plan.n_train_new, plan.n_extra, plan.epochs, plan.n_train) == (
        12, 5, 7, 6, 8, 13,
    )


def test_plan_counts_none(tmp_path):
    project, _ = labeled_project(tmp_path, counts=(12,))
    plan = _plan(project, make_library(tmp_path), training_data="none")
    assert (plan.n_extra, plan.n_train) == (0, 7)


def test_plan_counts_full_use_the_shuffle_train_rows(tmp_path):
    project, _ = labeled_project(tmp_path, counts=(12,))
    library = make_library(tmp_path, source_project=fake_dlc_project(tmp_path / "dlc"))
    plan = _plan(project, library, training_data="full")  # full_set_dir None -> base model's source project
    assert (plan.n_extra, plan.n_train) == (4, 11)  # train indices [0, 2, 3, 5] -> 4 rows


def test_plan_full_set_dir_setting_overrides_the_source_project(tmp_path):
    project, _ = labeled_project(tmp_path, counts=(12,))
    dlc = fake_dlc_project(tmp_path / "dlc")
    plan = _plan(project, make_library(tmp_path), training_data="full", full_set_dir=str(dlc))
    assert plan.n_extra == 4


def test_plan_heldout_matches_the_split_of_the_approved_keys(tmp_path):
    project, _ids = labeled_project(tmp_path, counts=(7, 5))
    keys = sorted((vid, f) for vid, frames in project.approved_labels().items() for f in frames)
    plan = _plan(project, make_library(tmp_path))
    assert plan.heldout == tuple(sorted(heldout_split(keys, 0.10, 5)[1]))


def test_plan_train_and_heldout_partition_the_approved_frames(tmp_path):
    project, ids = labeled_project(tmp_path, counts=(7, 5))
    plan = _plan(project, make_library(tmp_path))
    every = sorted((vid, f) for vid, n in zip(ids, (7, 5)) for f in range(n))
    assert (sorted(plan.train + plan.heldout), set(plan.train) & set(plan.heldout)) == (every, set())


def test_plan_heldout_and_train_are_sorted_tuples(tmp_path):
    project, _ = labeled_project(tmp_path, counts=(7, 5))
    plan = _plan(project, make_library(tmp_path))
    assert (plan.heldout, plan.train) == (tuple(sorted(plan.heldout)), tuple(sorted(plan.train)))


def test_unapproved_frames_excluded(tmp_path):
    project, (a,) = labeled_project(tmp_path, counts=(14,), approve=False)
    for f in range(8):
        project.set_review_decision(a, f, "approved")
    for f in (8, 9, 10):
        project.set_review_decision(a, f, "rejected")
    project.set_review_decision(a, 11, "relabel")  # frames 12, 13 stay unreviewed
    assert _plan(project, make_library(tmp_path)).n_approved == 8


@pytest.mark.parametrize(
    "training_data, preset, epochs", [("replay", "standard", 8), ("none", "quick", 30), ("full", "thorough", 5)]
)
def test_plan_epochs_from_presets(tmp_path, training_data, preset, epochs):
    project, _ = labeled_project(tmp_path, counts=(12,))
    library = make_library(tmp_path, source_project=fake_dlc_project(tmp_path / "dlc"))
    assert _plan(project, library, training_data=training_data, preset=preset).epochs == epochs


def test_plan_rejects_too_few_labels(tmp_path):
    project, _ = labeled_project(tmp_path, counts=(5,))
    with pytest.raises(ModelError, match=r"(?s)(?=.*6)(?=.*5)"):
        _plan(project, make_library(tmp_path))


def test_plan_too_few_labels_message(tmp_path):
    project, _ = labeled_project(tmp_path, counts=(3,))
    with pytest.raises(ModelError) as exc:
        _plan(project, make_library(tmp_path))
    assert str(exc.value) == "Fine-tuning needs at least 6 approved labels; this project has 3."


def test_plan_counts_only_approved_labels_for_the_minimum(tmp_path):
    project, (a,) = labeled_project(tmp_path, counts=(8,))
    for f in range(3):
        project.set_review_decision(a, f, "rejected")  # 5 approved left
    with pytest.raises(ModelError):
        _plan(project, make_library(tmp_path))


def test_plan_rejects_taken_name(tmp_path):
    project, _ = labeled_project(tmp_path, counts=(12,))
    with pytest.raises(ModelError):
        _plan(project, make_library(tmp_path), name="base")


@pytest.mark.parametrize("name", ["", "bad name", "../x"])
def test_plan_rejects_invalid_name(tmp_path, name):
    project, _ = labeled_project(tmp_path, counts=(12,))
    with pytest.raises(ModelError):
        _plan(project, make_library(tmp_path), name=name)


def test_plan_full_unavailable_reason(tmp_path):
    project, _ = labeled_project(tmp_path, counts=(12,))
    with pytest.raises(ModelError, match="not found"):
        _plan(project, make_library(tmp_path), training_data="full", full_set_dir=str(tmp_path / "nope"))


def test_plan_full_unavailable_message_has_prefix(tmp_path):
    project, _ = labeled_project(tmp_path, counts=(12,))
    with pytest.raises(ModelError, match="Full base training set unavailable: "):
        _plan(project, make_library(tmp_path), training_data="full", full_set_dir=str(tmp_path / "nope"))


def test_plan_replay_without_replay_set_is_refused(tmp_path):
    project, _ = labeled_project(tmp_path, counts=(12,))
    with pytest.raises(ModelError):
        _plan(project, make_library(tmp_path, replay=False))


def test_plan_unknown_preset_is_a_value_error(tmp_path):
    project, _ = labeled_project(tmp_path, counts=(12,))
    with pytest.raises(ValueError):
        _plan(project, make_library(tmp_path), preset="turbo")


def test_plan_unknown_training_data_is_a_value_error(tmp_path):
    project, _ = labeled_project(tmp_path, counts=(12,))
    with pytest.raises(ValueError):
        _plan(project, make_library(tmp_path), training_data="everything")


# -- estimate_seconds -------------------------------------------------------------------------------------------
def _plan_420():
    return FineTunePlan(n_approved=405, n_test=5, n_train_new=400, n_extra=20, epochs=8, heldout=(), train=())


def test_estimate_seconds_cpu():
    assert _plan_420().estimate_seconds("cpu") == 16860.0  # 60 + 8 epochs * 420 images * 5.0 s


def test_estimate_seconds_cuda():
    assert _plan_420().estimate_seconds("cuda:0") == 1740.0  # 60 + 8 * 420 * 0.5


def test_estimate_constants():
    assert (FIXED_OVERHEAD_S, SECONDS_PER_IMAGE) == (60.0, {"cuda": 0.5, "cpu": 5.0})


# -- mean_pixel_error -------------------------------------------------------------------------------------------
def _pose(base: float = 10.0) -> Pose:
    xy = np.stack([base + np.arange(len(KEYPOINTS)), np.full(len(KEYPOINTS), base)], axis=1)
    return Pose(xy=xy)


def _shift(pose: Pose, dx: float, dy: float) -> Pose:
    return Pose(xy=pose.xy + np.array([dx, dy]))


def test_mean_pixel_error():
    truth = {("a", 1): _pose(10.0), ("a", 2): _pose(20.0)}
    predicted = {k: _shift(p, 3, 4) for k, p in truth.items()}  # distance 5 on every point
    assert mean_pixel_error(truth, predicted) == pytest.approx(5.0, abs=1e-9)


def test_mean_pixel_error_ignores_nan_truth_points():
    base = _pose()
    xy = base.xy.copy()
    xy[[0, 5]] = np.nan
    truth = {("a", 1): Pose(xy=xy)}
    assert mean_pixel_error(truth, {("a", 1): _shift(base, 3, 4)}) == pytest.approx(5.0, abs=1e-9)


def test_mean_pixel_error_ignores_nan_predicted_points():
    base = _pose()
    pred = _shift(base, 3, 4).xy.copy()
    pred[2] = np.nan
    assert mean_pixel_error({("a", 1): base}, {("a", 1): Pose(xy=pred)}) == pytest.approx(5.0, abs=1e-9)


def test_mean_pixel_error_is_pooled_over_keypoints_not_frames():
    # frame 1: 12 points off by 5; frame 2: 6 finite points off by 10 (the other 6 truth points are NaN).
    # pooled = (12 * 5 + 6 * 10) / 18 = 120 / 18 = 6.666...; a mean of the two frame means would be 7.5.
    p1, p2 = _pose(10.0), _pose(20.0)
    xy2 = p2.xy.copy()
    xy2[6:] = np.nan
    truth = {("a", 1): p1, ("a", 2): Pose(xy=xy2)}
    predicted = {("a", 1): _shift(p1, 3, 4), ("a", 2): _shift(Pose(xy=xy2), 6, 8)}
    assert mean_pixel_error(truth, predicted) == pytest.approx(120 / 18, abs=1e-9)


def test_mean_pixel_error_uses_only_keys_in_both():
    p = _pose()
    truth = {("a", 1): p, ("a", 2): p}
    predicted = {("a", 2): _shift(p, 3, 4), ("a", 3): _shift(p, 300, 400)}
    assert mean_pixel_error(truth, predicted) == pytest.approx(5.0, abs=1e-9)


def test_mean_pixel_error_of_disjoint_keys_is_nan():
    p = _pose()
    assert np.isnan(mean_pixel_error({("a", 1): p}, {("a", 2): p}))


def test_mean_pixel_error_with_nothing_finite_is_nan():
    empty = Pose.empty()
    assert np.isnan(mean_pixel_error({("a", 1): empty}, {("a", 1): _pose()}))
