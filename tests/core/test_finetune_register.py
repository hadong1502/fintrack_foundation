"""Fix-round tests for ticket #13: a trained model is never lost at registration; device and text minors."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from test_finetune_run import env  # noqa: F401  (the fake-training fixture)

from fintrack.core import ModelError, ModelLibrary, write_model_package
from fintrack.core import device as device_module
from fintrack.core import finetune, finetune_dlc, models
from fintrack.core.finetune import FineTunePlan, _training_text, free_model_name


def _package(tmp_path, name="pkg-model"):
    weights = tmp_path / f"{name}.pt"
    config = tmp_path / f"{name}.yaml"
    weights.write_bytes(b"w")
    config.write_text("x: 1\n")
    return write_model_package(tmp_path / "staging" / name, name=name, weights=weights, config=config).path


def _fail_into(monkeypatch, root: Path, times: int | None):
    """os.replace raises PermissionError for moves into `root` (`times` times, or always when None)."""
    real, count = os.replace, {"n": 0}

    def flaky(src, dst, *a, **k):
        if Path(dst).parent == root and (times is None or count["n"] < times):
            count["n"] += 1
            raise PermissionError(5, "Access is denied")
        return real(src, dst, *a, **k)

    monkeypatch.setattr(os, "replace", flaky)
    monkeypatch.setattr(models, "_REPLACE_DELAY_S", 0.0)
    return count


def test_install_retries_a_permission_error(tmp_path, monkeypatch):
    library = ModelLibrary(tmp_path / "lib")
    package = _package(tmp_path)
    count = _fail_into(monkeypatch, library.root, 2)
    info = library.register(package)
    assert info.name == "pkg-model" and count["n"] == 2


def test_install_gives_up_after_six_tries(tmp_path, monkeypatch):
    library = ModelLibrary(tmp_path / "lib")
    package = _package(tmp_path)
    count = _fail_into(monkeypatch, library.root, None)
    with pytest.raises(ModelError):
        library.register(package)
    assert count["n"] == 6


def test_registration_failure_keeps_the_trained_package(env, monkeypatch):  # noqa: F811
    _fail_into(monkeypatch, env.library.root, None)
    with pytest.raises(ModelError) as caught:
        finetune.fine_tune(env.project, env.parent, env.library, env.settings, device="cpu")
    kept = [p for p in env.library.root.glob("failed-child-*") if p.is_dir()]
    assert len(kept) == 1
    assert str(kept[0]) in str(caught.value)
    assert (kept[0] / "weights.pt").read_bytes() == b"trained-weights"
    assert (kept[0] / "fintrack_model.json").is_file()
    assert [m.name for m in env.library.list()] == ["base"]
    assert not list(env.library.root.glob(".finetune-*"))


def test_name_taken_during_training_gets_a_suffix(env, monkeypatch, tmp_path):  # noqa: F811
    real_train = finetune_dlc.train

    def train_and_register_elsewhere(*args):
        env.library.register(_package(tmp_path, "child"))
        return real_train(*args)

    monkeypatch.setattr(finetune_dlc, "train", train_and_register_elsewhere)
    result = finetune.fine_tune(env.project, env.parent, env.library, env.settings, device="cpu")
    assert result.model.name == "child-2"
    assert result.model.path.name == "child-2"
    assert {m.name for m in env.library.list()} == {"base", "child", "child-2"}


def test_free_model_name(tmp_path):
    library = ModelLibrary(tmp_path / "lib")
    library.register(_package(tmp_path, "m"))
    library.register(_package(tmp_path, "m-2"))
    assert free_model_name(library, "m") == "m-3"
    assert free_model_name(library, "other") == "other"


def test_cuda_unavailable_reports_and_records_the_cpu(env, monkeypatch):  # noqa: F811
    monkeypatch.setattr(device_module, "_probe_cuda", lambda index=0: None)
    messages = []
    result = finetune.fine_tune(
        env.project, env.parent, env.library, env.settings, progress=lambda p: messages.append(p.message),
        device="cuda",
    )
    assert "No GPU available: training on the CPU" in messages
    assert result.model.settings["device"] == "cpu"
    assert env.calls.train[0]["device"] == "cpu"


def test_training_text_says_1_video():
    plan = FineTunePlan(6, 5, 1, 0, 1, (), (("v", 1),))
    assert _training_text(plan, "none") == "1 new labels (1 video) only"
    plan = FineTunePlan(6, 5, 2, 0, 1, (), (("v", 1), ("w", 2)))
    assert _training_text(plan, "none") == "2 new labels (2 videos) only"
