"""Final-review fixes for ticket #13: held-out frames across generations, cancel during preparation, parent copy."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from finetune_fakes import labeled_pose
from test_finetune_register import _package
from test_finetune_run import env  # noqa: F401  (the fake-training fixture)

from fintrack.core import FineTuneSettings, ModelError, Pose, finetune, finetune_data, finetune_dlc, heldout_split, plan_fine_tune
from fintrack.core.errors import FineTuneCancelled
from fintrack.core.finetune_data import write_full_set, write_new_labels, write_replay
from fintrack.core.types import CancelToken


def _key(text):
    vid, _, frame = text.rpartition(":")
    return vid, int(frame)


def _generic_predictor(monkeypatch):
    """Scoring only needs some pose per frame (the env fake knows just the first 12 frames)."""
    from fakes import FakePredictor

    monkeypatch.setattr(
        finetune, "_predictor_factory",
        lambda info, device: FakePredictor(poses=lambda frame: Pose(xy=np.zeros((12, 2)), likelihood=np.full(12, 0.9))),
    )


def _add_labels(env, frames):  # noqa: F811
    vid = env.ids[0]
    labels = env.project.labels(vid)
    for f in frames:
        labels[f] = labeled_pose(0, f)
    env.project.save_labels(vid, labels)
    for f in frames:
        env.project.set_review_decision(vid, f, "approved")


def _fine_tune(env, parent, name):  # noqa: F811
    settings = replace(env.settings, name=name)
    return finetune.fine_tune(env.project, parent, env.library, settings, device="cpu")


def test_second_generation_keeps_heldout_and_never_holds_out_trained_frames(env, monkeypatch):  # noqa: F811
    _generic_predictor(monkeypatch)
    first = _fine_tune(env, env.parent, "gen1").model
    held, trained = set(first.settings["heldout"]), set(first.settings["trained_on"])
    assert len(held) == 5 and held.isdisjoint(trained) and first.settings["project"]
    _add_labels(env, range(12, 18))
    new = {f"{env.ids[0]}:{f}" for f in range(12, 18)}
    plan = plan_fine_tune(env.project, first, env.library, replace(env.settings, name="gen2"))
    planned = {f"{v}:{f}" for v, f in plan.heldout}
    assert planned <= held | new
    assert planned.isdisjoint(trained)
    assert held <= planned
    second = _fine_tune(env, first, "gen2").model
    assert set(second.settings["trained_on"]) >= trained
    assert set(second.settings["heldout"]).isdisjoint(second.settings["trained_on"])


def test_grandchild_trained_on_includes_every_earlier_generation(env, monkeypatch):  # noqa: F811
    _generic_predictor(monkeypatch)
    first = _fine_tune(env, env.parent, "gen1").model
    _add_labels(env, range(12, 18))
    second = _fine_tune(env, first, "gen2").model
    _add_labels(env, [18, 19])
    third_plan = plan_fine_tune(env.project, second, env.library, replace(env.settings, name="gen3"))
    held_before = set(second.settings["heldout"])
    assert held_before <= {f"{v}:{f}" for v, f in third_plan.heldout}
    assert {f"{v}:{f}" for v, f in third_plan.heldout}.isdisjoint(second.settings["trained_on"])
    assert set(second.settings["trained_on"]) > set(first.settings["trained_on"])


def test_too_few_new_labels_is_refused(env, monkeypatch):  # noqa: F811
    _generic_predictor(monkeypatch)
    first = _fine_tune(env, env.parent, "gen1").model
    for key in first.settings["heldout"]:
        vid, frame = _key(key)
        env.project.set_review_decision(vid, frame, None)
    _add_labels(env, [12, 13])
    with pytest.raises(ModelError, match=r"Add at least 3 new labels that gen1 was not trained on\."):
        plan_fine_tune(env.project, first, env.library, replace(env.settings, name="gen2"))


def test_other_project_or_base_parent_gets_the_plain_split(env, monkeypatch):  # noqa: F811
    _generic_predictor(monkeypatch)
    first = _fine_tune(env, env.parent, "gen1").model
    keys = sorted((v, f) for v, frames in env.project.approved_labels().items() for f in frames)
    plain = heldout_split(keys, 0.10, 5)[1]
    elsewhere = replace(first, settings={**first.settings, "project": "S:/somewhere/else"})
    assert list(plan_fine_tune(env.project, elsewhere, env.library, replace(env.settings, name="x")).heldout) == plain
    base_plan = plan_fine_tune(env.project, env.parent, env.library, replace(env.settings, name="y"))
    assert list(base_plan.heldout) == plain


def test_removing_the_parent_during_training_still_registers_the_child(env, monkeypatch, tmp_path):  # noqa: F811
    mid = env.library.register(_package(tmp_path, "mid"))
    real_train = finetune_dlc.train

    def train_and_remove_parent(*args):
        env.library.remove("mid")
        return real_train(*args)

    monkeypatch.setattr(finetune_dlc, "train", train_and_remove_parent)
    result = _fine_tune(env, mid, "orphan")
    assert result.model.name == "orphan" and result.model.parent == "mid"
    assert np.isfinite(result.parent_heldout_error_px)
    assert "mid" not in [m.name for m in env.library.list()]


def test_cancel_during_data_preparation_stops_at_the_next_file(env, monkeypatch):  # noqa: F811
    token = CancelToken()
    copied = []
    real = finetune_data.shutil.copyfile

    def copy_and_cancel(src, dst, *a, **k):
        real(src, dst, *a, **k)
        if "labels" in str(src):  # the label PNGs, not the parent copy
            copied.append(src)
            token.cancel()

    monkeypatch.setattr(finetune_data.shutil, "copyfile", copy_and_cancel)
    with pytest.raises(FineTuneCancelled):
        finetune.fine_tune(env.project, env.parent, env.library, env.settings, cancel=token, device="cpu")
    assert len(copied) == 1
    assert env.calls.train == []
    assert [m.name for m in env.library.list()] == ["base"]
    assert not list(env.library.root.glob(".finetune-*"))


def _count_then_cancel():
    calls = {"n": 0}

    def check():
        calls["n"] += 1
        if calls["n"] > 1:
            raise FineTuneCancelled("cancelled")

    return check


def test_write_new_labels_checks_cancel_per_frame(env, tmp_path):  # noqa: F811
    labels = env.project.approved_labels()
    with pytest.raises(FineTuneCancelled):
        write_new_labels(env.project, labels, tmp_path / "out", _count_then_cancel())
    assert len(list((tmp_path / "out").rglob("*.png"))) == 1


def test_write_replay_checks_cancel_per_file(env, tmp_path):  # noqa: F811
    replay = env.library.replay_set("base")
    with pytest.raises(FineTuneCancelled):
        write_replay(replay, tmp_path / "out", _count_then_cancel())
    assert len(list((tmp_path / "out").rglob("*.png"))) <= 1


def test_write_full_set_checks_cancel_per_folder(tmp_path):
    import pandas as pd

    index = pd.MultiIndex.from_tuples([("labeled-data", "a", "i0.png"), ("labeled-data", "b", "i1.png")])
    frames = pd.DataFrame({"x": [1.0, 2.0]}, index=index)
    with pytest.raises(FineTuneCancelled):
        write_full_set(frames, tmp_path / "out", _count_then_cancel())
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["a"]


def test_failed_package_message_says_how_to_keep_it(env, monkeypatch):  # noqa: F811
    def refuse(self, package_dir):
        raise ModelError("no way")

    monkeypatch.setattr(type(env.library), "register", refuse)
    with pytest.raises(ModelError, match="Import it from the Models tab to keep it"):
        finetune.fine_tune(env.project, env.parent, env.library, FineTuneSettings(name="child", preset="quick"),
                           device="cpu")
