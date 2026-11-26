"""Spec-review fix M1 (#1): an error while scoring the held-out frames after training never loses the trained model.
It is registered with the errors that could be measured (NaN for a failed one) and the evaluation error is reported
in the result and the final progress message."""

from __future__ import annotations

import math

import pytest
from test_finetune_run import env  # noqa: F401  (the fake-training fixture)

from fintrack.core import finetune, finetune_dlc


def _failing_scoring(monkeypatch, which: str):
    """The predictor of model `which` ("child" or "base") fails like a CUDA OOM."""
    real = finetune._predictor_factory

    def factory(info, device):
        if info.name == which:
            raise RuntimeError("CUDA out of memory")
        return real(info, device)

    monkeypatch.setattr(finetune, "_predictor_factory", factory)


def _run(env, progress=None):  # noqa: F811
    return finetune.fine_tune(env.project, env.parent, env.library, env.settings, progress=progress, device="cpu")


def test_child_scoring_error_still_registers_the_trained_model(env, monkeypatch):  # noqa: F811
    _failing_scoring(monkeypatch, "child")
    result = _run(env)
    assert [m.name for m in env.library.list()] == ["base", "child"]
    assert (env.library.get("child").path / "weights.pt").read_bytes() == b"trained-weights"
    assert math.isnan(result.heldout_error_px)
    assert result.parent_heldout_error_px == pytest.approx(10.0)
    assert "CUDA out of memory" in result.evaluation_error


def test_parent_scoring_error_keeps_the_childs_error(env, monkeypatch):  # noqa: F811
    _failing_scoring(monkeypatch, "base")
    result = _run(env)
    assert result.heldout_error_px == pytest.approx(5.0)
    assert math.isnan(result.parent_heldout_error_px)
    assert "CUDA out of memory" in result.evaluation_error
    assert [m.name for m in env.library.list()] == ["base", "child"]


def test_unreadable_heldout_frames_still_register_the_model(env, monkeypatch):  # noqa: F811
    """The project's label PNGs are half-rewritten (a concurrent label save) while the model trains."""
    real_train = finetune_dlc.train

    def train_then_corrupt(*args):
        snapshot = real_train(*args)
        for png in (env.project.folder / "labels").rglob("img*.png"):
            png.write_bytes(b"PNG half written")
        return snapshot

    monkeypatch.setattr(finetune_dlc, "train", train_then_corrupt)
    result = _run(env)
    assert [m.name for m in env.library.list()] == ["base", "child"]
    assert math.isnan(result.heldout_error_px) and math.isnan(result.parent_heldout_error_px)
    assert result.evaluation_error


def test_the_evaluation_error_is_in_the_final_progress_message(env, monkeypatch):  # noqa: F811
    _failing_scoring(monkeypatch, "child")
    seen = []
    _run(env, progress=seen.append)
    assert seen[-1].fraction == 1.0 and "CUDA out of memory" in seen[-1].message


def test_no_evaluation_error_on_a_clean_run(env):  # noqa: F811
    assert _run(env).evaluation_error is None


def test_scoring_error_leaves_no_temp_folder(env, monkeypatch):  # noqa: F811
    _failing_scoring(monkeypatch, "child")
    _run(env)
    assert not list(env.library.root.glob(".finetune-*"))
