"""Acceptance tests for fine_tune / run_fine_tune with DeepLabCut and the GPU replaced by fakes (ticket #13 task 2).

The fakes replace the functions of `fintrack.core.finetune_dlc` that fine_tune calls (build_dlc_project, create_dataset,
write_train_config, train) and `finetune._predictor_factory`. fine_tune must look them up on the module at call time
(`finetune_dlc.train(...)`, not `from ... import train`) so that the patches take effect.

Fixture project: two videos, labels v0 on frames 0-5 and v1 on frames 6-11 (12 approved), so a frame's grey level
(10 * frame) identifies it. The fake predictor returns the approved label plus (3, 4) px for the child (error 5.0
by the 3-4-5 triangle) and (6, 8) px for the parent (error 10.0). The held-out set is max(5, round(0.1 * 12)) = 5
frames, so 7 frames train.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fakes import FakePredictor
from finetune_fakes import SHUFFLE, fake_dlc_project, fake_replay, labeled_pose
from synthetic import write_avi

from fintrack.core import (
    LEARNING_RATE,
    SPLIT_SEED,
    FineTuneCancelled,
    FineTuneResult,
    FineTuneSettings,
    ModelError,
    ModelLibrary,
    Pose,
    Project,
    image_name,
    plan_fine_tune,
    read_collected_data,
    write_model_package,
)
from fintrack.core import finetune, finetune_dlc
from fintrack.core.finetune import run_fine_tune
from fintrack.core.finetune_data import full_set_frames, full_set_status
from fintrack.core.types import CancelToken

EPOCHS, STEPS = 2, 4  # the fake train: 2 epochs x 4 steps, loss 1.0 -> 0.5
RECORD_KEYS = {
    "preset", "epochs", "learning_rate", "batch_size", "training_data", "n_train_new", "n_extra", "n_test",
    "heldout", "split_seed", "device", "train_seconds", "parent_heldout_error_px",
}


def _project(tmp_path):
    project = Project.create(tmp_path / "proj")
    ids = project.add_videos([write_avi(tmp_path / f"v{v}.avi", n=20) for v in range(2)])
    spans = [range(0, 6), range(6, 12)]
    truth = {}
    for v, (vid, span) in enumerate(zip(ids, spans)):
        project.save_labels(vid, {f: labeled_pose(v, f) for f in span})
        for f in span:
            project.set_review_decision(vid, f, "approved")
            truth[f] = labeled_pose(v, f).xy
    return project, ids, truth


def _library(tmp_path) -> ModelLibrary:
    weights = tmp_path / "w.pt"
    config = tmp_path / "c.yaml"
    weights.write_bytes(b"parent-weights")
    config.write_text("train_settings:\n  batch_size: 2\n")
    write_model_package(
        tmp_path / "lib" / "base", name="base", weights=weights, config=config, is_base=True,
        settings={"shuffle": SHUFFLE}, training_data="fake base", replay_dir=fake_replay(tmp_path / "replay_src"),
    )
    return ModelLibrary(tmp_path / "lib")


def _keys(labeled_data):
    """((folder, image) rows of every CollectedData file, (folder, image) of every png) under a labeled-data folder."""
    rows = [
        (h5.parent.name, name)
        for h5 in sorted(labeled_data.glob("*/CollectedData_fintrack.h5"))
        for name in read_collected_data(h5)
    ]
    pngs = [(p.parent.name, p.name) for p in sorted(labeled_data.glob("*/*.png"))]
    return rows, pngs


def _leftovers(library) -> list:
    return sorted(p.name for p in library.root.glob(".finetune-*"))


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setitem(finetune.PRESET_EPOCHS["replay"], "quick", EPOCHS)
    project, ids, truth = _project(tmp_path)
    library = _library(tmp_path)
    parent = library.get("base")
    settings = FineTuneSettings(name="child", preset="quick", training_data="replay")
    calls = SimpleNamespace(
        build=[], dataset=[], train_config=[], train=[], predictors=[], cancel=CancelToken(), cancel_at=None,
        boom=False,
    )

    def fake_build(root, folders):
        rows, pngs = _keys(root / "labeled-data")
        calls.build.append({"root": root, "folders": list(folders), "rows": rows, "pngs": pngs})
        config = root / "config.yaml"
        config.write_text("fake: true\n")
        return config

    def fake_dataset(config, heldout):
        calls.dataset.append(set(heldout))
        generated = config.parent / "train" / "pytorch_config.yaml"
        generated.parent.mkdir(parents=True, exist_ok=True)
        generated.write_text("fake: true\n")
        return generated

    def fake_train_config(generated, parent_info, epochs, batch_size):
        calls.train_config.append(
            {"generated": generated, "parent": parent_info.name, "epochs": epochs, "batch_size": batch_size}
        )
        return {"train_settings": {"epochs": epochs, "batch_size": batch_size}}

    def fake_train(config, device, on_step, on_epoch):
        calls.train.append({"config": config, "device": device})
        if calls.boom:
            raise RuntimeError("boom")
        k = 0
        for epoch in range(1, EPOCHS + 1):
            losses = []
            for step in range(1, STEPS + 1):
                loss = 1.0 - 0.5 * k / (EPOCHS * STEPS - 1)
                k += 1
                losses.append(loss)
                if calls.cancel_at == (epoch, step):
                    calls.cancel.cancel()
                on_step(epoch, step, STEPS, loss)
            on_epoch(epoch, float(np.mean(losses)))
        snapshot = config.parent / "snapshot-final.pt"
        snapshot.write_bytes(b"trained-weights")
        return snapshot

    def factory(info, device):
        calls.predictors.append((info.name, device))
        offset = np.array([6.0, 8.0]) if info.name == "base" else np.array([3.0, 4.0])
        return FakePredictor(
            poses=lambda frame: Pose(
                xy=truth[int(round(float(frame.mean()) / 10))] + offset, likelihood=np.full(12, 0.9)
            )
        )

    monkeypatch.setattr(finetune_dlc, "build_dlc_project", fake_build)
    monkeypatch.setattr(finetune_dlc, "create_dataset", fake_dataset)
    monkeypatch.setattr(finetune_dlc, "write_train_config", fake_train_config)
    monkeypatch.setattr(finetune_dlc, "train", fake_train)
    monkeypatch.setattr(finetune, "_predictor_factory", factory)
    return SimpleNamespace(project=project, ids=ids, library=library, parent=parent, settings=settings, calls=calls)


def _run(env, progress=None, cancel=None):
    return finetune.fine_tune(
        env.project, env.parent, env.library, env.settings, progress=progress, cancel=cancel, device="cpu"
    )


def _expected_heldout_keys(env) -> set[tuple[str, str]]:
    """(folder, image) of the plan's held-out frames: new labels go to new000, new001, ... in video order."""
    plan = plan_fine_tune(env.project, env.parent, env.library, env.settings)
    folder = {vid: f"new{n:03d}" for n, vid in enumerate(env.ids)}
    return {(folder[vid], image_name(frame)) for vid, frame in plan.heldout}


# -- result and record --------------------------------------------------------------------------------------------
def test_fine_tune_registers_model_with_record(env):
    result = _run(env)
    got = (
        result.model.name, result.model.parent, result.heldout_error_px, result.parent_heldout_error_px,
        [m.name for m in env.library.list()],
    )
    assert got == ("child", "base", pytest.approx(5.0), pytest.approx(10.0), ["base", "child"])


def test_fine_tune_returns_a_result(env):
    assert isinstance(_run(env), FineTuneResult)


def test_record_holds_the_settings_keys(env):
    _run(env)
    assert RECORD_KEYS <= set(env.library.get("child").settings)


def test_record_counts_and_hyperparameters(env):
    _run(env)
    s = env.library.get("child").settings
    got = {
        k: s[k]
        for k in ("preset", "epochs", "training_data", "n_train_new", "n_extra", "n_test", "batch_size", "split_seed",
                  "device")
    }
    assert got == {
        "preset": "quick", "epochs": EPOCHS, "training_data": "replay", "n_train_new": 7, "n_extra": 6, "n_test": 5,
        "batch_size": 1, "split_seed": SPLIT_SEED, "device": "cpu",
    }


def test_record_learning_rate(env):
    _run(env)
    assert env.library.get("child").settings["learning_rate"] == LEARNING_RATE


def test_record_lists_heldout_frames_as_video_id_colon_frame(env):
    plan = plan_fine_tune(env.project, env.parent, env.library, env.settings)
    _run(env)
    assert env.library.get("child").settings["heldout"] == [f"{vid}:{frame}" for vid, frame in plan.heldout]


def test_record_holds_both_heldout_errors(env):
    _run(env)
    model = env.library.get("child")
    assert (model.heldout_error_px, model.settings["parent_heldout_error_px"]) == (
        pytest.approx(5.0), pytest.approx(10.0)
    )


def test_record_train_seconds_is_a_non_negative_number(env):
    _run(env)
    seconds = env.library.get("child").settings["train_seconds"]
    assert isinstance(seconds, (int, float)) and seconds >= 0


def test_training_data_text_names_new_labels_and_replay_set(env):
    _run(env)
    text = env.library.get("child").training_data
    assert ("new labels" in text, "replay set" in text) == (True, True)


def test_registered_weights_are_the_trained_snapshot(env):
    _run(env)
    assert (env.library.get("child").path / "weights.pt").read_bytes() == b"trained-weights"


def test_training_runs_on_the_requested_device_with_epochs_and_batch_from_the_plan(env):
    _run(env)
    cfg = env.calls.train_config[0]
    assert (env.calls.train[0]["device"], cfg["epochs"], cfg["batch_size"], cfg["parent"]) == ("cpu", EPOCHS, 1, "base")


def test_both_models_are_scored_on_the_heldout_frames(env):
    _run(env)
    assert sorted(name for name, _ in env.calls.predictors) == ["base", "child"]


# -- what DeepLabCut is given -------------------------------------------------------------------------------------
def test_dlc_project_built_from_new_and_replay_folders(env):
    _run(env)
    assert set(env.calls.build[0]["folders"]) == {"new000", "new001", "r0", "r1"}


def test_heldout_never_passed_as_training(env):
    expected = _expected_heldout_keys(env)
    _run(env)
    assert env.calls.dataset == [expected]


def test_heldout_frames_are_written_exactly_once(env):
    expected = _expected_heldout_keys(env)
    _run(env)
    build = env.calls.build[0]
    assert len(expected) == 5 and all(build["rows"].count(k) == 1 and build["pngs"].count(k) == 1 for k in expected)


# -- progress -----------------------------------------------------------------------------------------------------
def _progress(env):
    log = []
    _run(env, progress=log.append)
    return log


def test_progress_monotonic_with_loss(env):
    log = _progress(env)
    fractions = [p.fraction for p in log]
    losses = [p for p in log if p.loss is not None]
    assert (fractions == sorted(fractions), fractions[0] <= 0.05, fractions[-1], len(losses) >= 2) == (
        True, True, 1.0, True
    )


def test_progress_losses_come_from_training(env):
    losses = [p.loss for p in _progress(env) if p.loss is not None]
    assert losses and all(0.5 - 1e-9 <= x <= 1.0 + 1e-9 for x in losses)


def test_progress_training_stays_between_5_and_90_percent(env):
    fractions = [p.fraction for p in _progress(env) if p.loss is not None]
    assert fractions and all(0.05 <= f <= 0.90 + 1e-9 for f in fractions)


def test_final_progress_message_mentions_the_heldout_error(env):
    message = _progress(env)[-1].message.lower().replace("-", "").replace(" ", "")
    assert "heldout" in message and "5.0" in message


# -- cancel, failure, sweep ---------------------------------------------------------------------------------------
def test_cancel_registers_nothing_and_cleans_up(env):
    env.calls.cancel_at = (1, 2)
    with pytest.raises(FineTuneCancelled):
        _run(env, cancel=env.calls.cancel)
    assert ([m.name for m in env.library.list()], _leftovers(env.library)) == (["base"], [])


def test_failure_cleans_up(env):
    env.calls.boom = True
    with pytest.raises(RuntimeError, match="boom"):
        _run(env)
    assert ([m.name for m in env.library.list()], _leftovers(env.library)) == (["base"], [])


def test_success_leaves_no_temp_folder(env):
    _run(env)
    assert _leftovers(env.library) == []


def test_fine_tune_sweeps_before_start(env):
    stale = env.library.root / ".finetune-old"
    (stale / "proj").mkdir(parents=True)
    (stale / "proj" / "x.txt").write_text("x")
    _run(env)
    assert not stale.exists()


# -- run_fine_tune (the JobRunner adapter) ------------------------------------------------------------------------
def _job(env, cancel):
    return run_fine_tune(
        lambda p: None, cancel, str(env.project.folder), "base", str(env.library.root), env.settings, "cpu"
    )


def test_run_fine_tune_returns_the_result(env):
    result = _job(env, CancelToken())
    assert (result.model.name, result.heldout_error_px) == ("child", pytest.approx(5.0))


def test_run_fine_tune_registers_in_the_library_it_was_given(env):
    _job(env, CancelToken())
    assert [m.name for m in ModelLibrary(env.library.root).list()] == ["base", "child"]


def test_run_fine_tune_returns_none_when_cancelled(env):
    env.calls.cancel_at = (1, 2)
    assert _job(env, env.calls.cancel) is None


def test_run_fine_tune_registers_nothing_when_cancelled(env):
    env.calls.cancel_at = (1, 2)
    _job(env, env.calls.cancel)
    assert ([m.name for m in env.library.list()], _leftovers(env.library)) == (["base"], [])


# -- a stale or corrupt full base training set --------------------------------------------------------------------
def _break(root, how):
    if how == "short":  # fewer merged rows than the pickle's train indices (they go up to row 5)
        h5 = next((root / "training-datasets").rglob("CollectedData_*.h5"))
        pd.read_hdf(h5).iloc[:4].to_hdf(h5, key="df_with_missing", mode="w")
    else:
        next((root / "training-datasets").rglob("Documentation_data-*.pickle")).write_bytes(b"this is not a pickle")


@pytest.mark.parametrize("how", ["short", "corrupt"])
def test_full_set_status_reports_corrupt_or_short_data(tmp_path, how):
    root = fake_dlc_project(tmp_path / "full")
    _break(root, how)
    path, reason = full_set_status(root, SHUFFLE)
    assert (path, "out of date" in reason) == (None, True)


@pytest.mark.parametrize("how", ["short", "corrupt"])
def test_full_set_frames_raises_model_error_on_corrupt_or_short_data(tmp_path, how):
    root = fake_dlc_project(tmp_path / "full")
    _break(root, how)
    with pytest.raises(ModelError):
        full_set_frames(root, SHUFFLE)
