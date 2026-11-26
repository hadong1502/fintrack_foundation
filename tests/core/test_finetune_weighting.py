"""Round-2 R2-2 (#1 stories 56-61): "Give new labels more weight".

FineTuneSettings.weight_new_labels (trailing field, default False). On, with replay or full training data, each
training new label is repeated k = max(1, round(n_extra / (2 * n_train_new))) times in DeepLabCut's train split, so new
labels make up about a third of each epoch; held-out frames are never repeated. Off, or with "none": k = 1.
FineTunePlan.repeat_new = k and n_train = k * n_train_new + n_extra (so the estimate covers the longer epochs).
The model record gains weight_new_labels and repeat_new. The repeats are copies of the new-label folder:
new000_r1 ... new000_r<k-1> hold its training images and labels (DeepLabCut's metadata rejects repeated train indices,
so each repeat must be a frame of its own); DeepLabCut loads and augments each copy separately.

Expected values are worked by hand from that formula:
- 19 approved -> 5 held out (max(5, round(1.9))), 14 train; replay 400 -> k = round(400 / 28) = round(14.29) = 14,
  n_train = 14 * 14 + 400 = 596 (the example in the round-2 requirements).
- 12 approved -> 7 train; full set with 56 train rows -> k = round(56 / 14) = 4, n_train = 7 * 4 + 56 = 84.
- 19 approved, replay 6 -> round(6 / 28) = 0 -> k = 1 (never below 1).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import fields

import pytest
from finetune_fakes import fake_dlc_project, fake_replay, labeled_project
from test_finetune_run import env, _run  # noqa: F401  (the fixture of the fine_tune tests, DeepLabCut faked)

from fintrack.core import (
    FIXED_OVERHEAD_S,
    SECONDS_PER_IMAGE,
    FineTunePlan,
    FineTuneSettings,
    ModelLibrary,
    image_name,
    plan_fine_tune,
    write_model_package,
)

SHUFFLE = 4


def _library(tmp_path, *, replay_folders=2, replay_per_folder=200, source_project=None) -> ModelLibrary:
    weights, config = tmp_path / "w.pt", tmp_path / "c.yaml"
    weights.write_bytes(b"w")
    config.write_text("x: 1\n")
    settings = {"shuffle": SHUFFLE}
    if source_project is not None:
        settings["source_project"] = str(source_project)
    replay = fake_replay(tmp_path / "replay_src", n_folders=replay_folders, per_folder=replay_per_folder)
    write_model_package(
        tmp_path / "lib" / "base", name="base", weights=weights, config=config, is_base=True, settings=settings,
        training_data="fake base", replay_dir=replay,
    )
    return ModelLibrary(tmp_path / "lib")


def _plan(project, library, **kw):
    settings = FineTuneSettings(name="child", **kw)
    return plan_fine_tune(project, library.get("base"), library, settings)


# -- settings -----------------------------------------------------------------------------------------------------
def test_weight_new_labels_is_a_trailing_field_off_by_default():
    assert ([f.name for f in fields(FineTuneSettings)][-1], FineTuneSettings(name="x").weight_new_labels) == (
        "weight_new_labels",
        False,
    )


# -- plan -----------------------------------------------------------------------------------------------------------
def test_replay_400_with_14_new_labels_repeats_them_14_times(tmp_path):
    project, _ = labeled_project(tmp_path, counts=(19,))
    plan = _plan(project, _library(tmp_path), weight_new_labels=True)
    assert (plan.n_train_new, plan.n_extra, plan.repeat_new, plan.n_train) == (14, 400, 14, 596)


def test_estimate_covers_the_repeated_images(tmp_path):
    project, _ = labeled_project(tmp_path, counts=(19,))
    plan = _plan(project, _library(tmp_path), weight_new_labels=True)  # standard replay: 8 epochs
    assert plan.estimate_seconds("cuda:0") == FIXED_OVERHEAD_S + 8 * 596 * SECONDS_PER_IMAGE["cuda"]


def test_full_set_repeats_new_labels_by_its_size(tmp_path):
    project, _ = labeled_project(tmp_path, counts=(12,))
    dlc = fake_dlc_project(tmp_path / "dlc", n_folders=2, per_folder=30, train_idx=tuple(range(56)))
    plan = _plan(project, _library(tmp_path, replay_per_folder=3), training_data="full", full_set_dir=str(dlc),
                 weight_new_labels=True)
    assert (plan.n_train_new, plan.n_extra, plan.repeat_new, plan.n_train) == (7, 56, 4, 84)


def test_new_labels_only_never_repeats(tmp_path):
    project, _ = labeled_project(tmp_path, counts=(19,))
    plan = _plan(project, _library(tmp_path), training_data="none", weight_new_labels=True)
    assert (plan.repeat_new, plan.n_train) == (1, 14)


def test_weighting_off_never_repeats(tmp_path):
    project, _ = labeled_project(tmp_path, counts=(19,))
    plan = _plan(project, _library(tmp_path))
    assert (plan.repeat_new, plan.n_train) == (1, 414)


def test_repeat_is_never_below_one(tmp_path):
    project, _ = labeled_project(tmp_path, counts=(19,))
    plan = _plan(project, _library(tmp_path, replay_per_folder=3), weight_new_labels=True)
    assert (plan.repeat_new, plan.n_train) == (1, 20)


def test_plan_n_train_counts_the_repeats():
    plan = FineTunePlan(n_approved=15, n_test=5, n_train_new=10, n_extra=60, epochs=3, heldout=(), train=(),
                        repeat_new=3)
    assert plan.n_train == 90


def test_plan_repeat_defaults_to_one():
    plan = FineTunePlan(n_approved=15, n_test=5, n_train_new=10, n_extra=60, epochs=3, heldout=(), train=())
    assert (plan.repeat_new, plan.n_train) == (1, 70)


# -- fine_tune (DeepLabCut faked, see test_finetune_run) -----------------------------------------------------------
@pytest.fixture()
def weighted(env):  # noqa: F811
    """The fine_tune env with a 100-frame replay set and weight_new_labels on: 12 approved -> 7 train, 5 held out,
    k = round(100 / 14) = 7."""
    fake_replay(env.library.replay_set("base"), n_folders=2, per_folder=50)
    env.settings = FineTuneSettings(name="child", preset="quick", training_data="replay", weight_new_labels=True)
    return env


def _new_folder(env):
    return {vid: f"new{n:03d}" for n, vid in enumerate(env.ids)}


def _base(folder: str) -> str:
    """new000_r3 -> new000: the folder a repeat copy was made from."""
    return folder.split("_r")[0]


def test_each_training_new_label_is_trained_on_k_times(weighted):
    plan = plan_fine_tune(weighted.project, weighted.parent, weighted.library, weighted.settings)
    _run(weighted)
    rows = weighted.calls.build[0]["rows"]  # (folder, image) of every CollectedData row DeepLabCut gets
    counts = Counter((_base(f), image) for f, image in rows if f.startswith("new"))
    folder = _new_folder(weighted)
    assert (plan.repeat_new, {counts[(folder[v], image_name(f))] for v, f in plan.train}) == (7, {7})


def test_heldout_frames_are_never_repeated(weighted):
    plan = plan_fine_tune(weighted.project, weighted.parent, weighted.library, weighted.settings)
    _run(weighted)
    rows = weighted.calls.build[0]["rows"]
    counts = Counter((_base(f), image) for f, image in rows if f.startswith("new"))
    folder = _new_folder(weighted)
    held = {(folder[v], image_name(f)) for v, f in plan.heldout}
    assert ({counts[k] for k in held}, weighted.calls.dataset[0] == held) == ({1}, True)


def test_every_repeat_has_its_image_and_label(weighted):
    _run(weighted)
    build = weighted.calls.build[0]
    assert sorted(build["rows"]) == sorted(build["pngs"])


def test_replay_frames_are_not_repeated(weighted):
    _run(weighted)
    rows = weighted.calls.build[0]["rows"]
    replay = [r for r in rows if not r[0].startswith("new")]
    assert (len(replay), len(set(replay))) == (100, 100)


def test_record_holds_the_weighting(weighted):
    _run(weighted)
    s = weighted.library.get("child").settings
    assert (s["weight_new_labels"], s["repeat_new"]) == (True, 7)


def test_record_without_weighting(env):  # noqa: F811
    _run(env)
    s = env.library.get("child").settings
    assert (s["weight_new_labels"], s["repeat_new"]) == (False, 1)


def test_no_copies_without_weighting(env):  # noqa: F811
    _run(env)
    assert sorted({f for f, _ in env.calls.build[0]["rows"] if f.startswith("new")}) == ["new000", "new001"]


def test_training_data_text_mentions_the_repeats(weighted):
    _run(weighted)
    assert "x7" in weighted.library.get("child").training_data
