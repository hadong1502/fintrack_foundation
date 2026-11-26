"""Acceptance tests for the DeepLabCut training driver (ticket #13 task 2): real DeepLabCut, CPU, no training, plus two
GPU end-to-end runs. See #13 (fine-tuning) in the spec for the decisions pinned here.

DeepLabCut facts used as the source of expected values (research report on DeepLabCut 3 fine-tuning, Q1/Q2/Q7):
- the held-out frames are DeepLabCut's test split; its documentation pickle stores (data, train_idx, test_idx, fraction)
  with indices into the merged, index-sorted CollectedData file whose index is ("labeled-data", folder, image);
- the training config starts from the parent's pytorch_config.yaml (a DeepLabCut 3 file with the sections
  data, model, metadata, runner, train_settings) and changes only epochs, batch size, learning-rate schedule, snapshot
  and logger settings, the weight initialisation and the metadata paths.
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from finetune_fakes import fake_replay

from fintrack.core import (
    FineTuneSettings,
    JobRunner,
    JobStatus,
    ModelLibrary,
    Pose,
    Project,
    Predictor,
    write_model_package,
)
from fintrack.core import finetune, finetune_dlc
from fintrack.core.finetune import run_fine_tune

pytestmark = pytest.mark.model

LAB_VIDEO = Path(
    "S:/coding/trapani_lab/new_code/dlc/new_data_dlc_100f_20260402_061312-HD-2026-04-02/videos/"
    "AX_240913_myoChR2_5d_1_R10_000000.avi"
)
HELDOUT = {("r0", "img001.png"), ("r0", "img004.png"), ("r1", "img000.png"), ("r1", "img002.png"), ("r1", "img005.png")}


def _read_config(path):
    from deeplabcut.pose_estimation_pytorch.config import read_config_as_dict

    return read_config_as_dict(str(path))


# -- the split ---------------------------------------------------------------------------------------------------
class _Lazy:
    """Builds the DeepLabCut project on first successful use, so that a failing driver fails the test, not a fixture."""

    def __init__(self, factory):
        self._factory, self._value = factory, None

    def __call__(self):
        if self._value is None:
            self._value = self._factory()
        return self._value


@pytest.fixture(scope="module")
def dlc_project(tmp_path_factory):
    """Callable -> (project root, config path, generated pytorch_config path, its original text) of a DeepLabCut
    project over 2 folders x 6 frames."""

    def build():
        root = tmp_path_factory.mktemp("dlcproj") / "proj"
        fake_replay(root, n_folders=2, per_folder=6)
        config = finetune_dlc.build_dlc_project(root, ["r0", "r1"])
        generated = finetune_dlc.create_dataset(config, set(HELDOUT))
        return root, config, generated, generated.read_text(encoding="utf-8")

    return _Lazy(build)


def test_build_dlc_project_writes_config_yaml_in_the_root(tmp_path):
    root = tmp_path / "proj"
    fake_replay(root, n_folders=2, per_folder=6)
    config = finetune_dlc.build_dlc_project(root, ["r0", "r1"])
    assert (config, config.is_file()) == (root / "config.yaml", True)


def _documentation(root):
    """(train keys, test keys) of the single documentation pickle, as (folder, image)."""
    (pkl,) = (root / "training-datasets").rglob("Documentation_data-*.pickle")
    (merged_file,) = pkl.parent.glob("CollectedData_*.h5")
    with open(pkl, "rb") as fh:
        _data, train_idx, test_idx, _fraction = pickle.load(fh)
    keys = [(i[1], i[2]) for i in pd.read_hdf(merged_file).index]
    return [keys[i] for i in train_idx], [keys[i] for i in test_idx]


def test_dlc_split_matches_heldout(dlc_project):
    _train, test = _documentation(dlc_project()[0])
    assert sorted(test) == sorted(HELDOUT)


def test_dlc_train_split_is_the_other_frames(dlc_project):
    train, _test = _documentation(dlc_project()[0])
    everything = {(f"r{f}", f"img{j:03d}.png") for f in range(2) for j in range(6)}
    assert sorted(train) == sorted(everything - HELDOUT)


def test_create_dataset_returns_the_generated_pytorch_config(dlc_project):
    root, _config, generated, _text = dlc_project()
    assert (generated.name, generated.parent.name, generated.is_file(), root in generated.parents) == (
        "pytorch_config.yaml", "train", True, True
    )


# -- the training config -----------------------------------------------------------------------------------------
@pytest.fixture()
def make_config(dlc_project, base_info):
    """make(epochs, batch): write_train_config over a fresh copy of the generated file -> (returned, read from disk)."""

    def make(epochs=10, batch=1):
        _root, _config, generated, text = dlc_project()
        generated.write_text(text, encoding="utf-8")
        returned = finetune_dlc.write_train_config(generated, base_info, epochs, batch)
        return returned, _read_config(generated)

    return make


def test_train_config_edits(make_config, base_info):
    cfg, _ = make_config(10, 1)
    got = {
        "epochs": cfg["train_settings"]["epochs"],
        "batch_size": cfg["train_settings"]["batch_size"],
        "dataloader_workers": cfg["train_settings"]["dataloader_workers"],
        "lr": cfg["runner"]["optimizer"]["params"]["lr"],
        "milestones": list(cfg["runner"]["scheduler"]["params"]["milestones"]),
        "lr_list": [list(x) for x in cfg["runner"]["scheduler"]["params"]["lr_list"]],
        "save_epochs": cfg["runner"]["snapshots"]["save_epochs"],
        "max_snapshots": cfg["runner"]["snapshots"]["max_snapshots"],
        "logger": cfg["logger"]["type"],
    }
    assert got == {
        "epochs": 10, "batch_size": 1, "dataloader_workers": 0, "lr": 1e-5, "milestones": [8], "lr_list": [[1e-6]],
        "save_epochs": 10, "max_snapshots": 1, "logger": "FintrackLogger",
    }


def test_train_config_starts_from_the_parents_weights_keeping_the_head(make_config, base_info):
    cfg, _ = make_config(10, 1)
    wi = cfg["train_settings"]["weight_init"]
    assert (
        Path(wi["customized_pose_checkpoint"]), wi["with_decoder"], wi["memory_replay"],
        list(wi["conversion_array"]), wi["dataset"],
    ) == (base_info.path / "weights.pt", True, False, list(range(12)), "superanimal_quadruped")


def test_train_config_keeps_data_and_model_sections_of_the_parent(make_config, base_info):
    cfg, _ = make_config(10, 1)
    parent = _read_config(base_info.path / "pytorch_config.yaml")
    assert (cfg["data"], cfg["model"]) == (parent["data"], parent["model"])


def test_train_config_keeps_the_extra_augmentation_of_the_parent(make_config, base_info):
    cfg, _ = make_config(10, 1)
    parent = _read_config(base_info.path / "pytorch_config.yaml")
    assert cfg["data"]["train"]["zf_extra_aug"] == parent["data"]["train"]["zf_extra_aug"]


def test_train_config_never_evaluates_on_the_heldout_frames(make_config):
    cfg, _ = make_config(10, 1)
    assert cfg["runner"]["eval_interval"] == 11  # epochs + 1


def test_train_config_has_seed_42(make_config):
    cfg, _ = make_config(10, 1)
    assert cfg["train_settings"]["seed"] == 42


def test_train_config_has_no_snapshot_path(make_config):
    cfg, _ = make_config(10, 1)
    assert "snapshot_path" not in str(cfg)  # it would resume the parent's epoch count


def test_train_config_does_not_save_optimizer_state(make_config):
    cfg, _ = make_config(10, 1)
    assert cfg["runner"]["snapshots"]["save_optimizer_state"] is False


def test_train_config_takes_metadata_paths_from_the_generated_file(make_config, dlc_project):
    _root, _config, generated, text = dlc_project()
    generated.write_text(text, encoding="utf-8")
    want = {k: _read_config(generated)["metadata"][k] for k in ("project_path", "pose_config_path")}
    cfg, _ = make_config(10, 1)
    assert {k: cfg["metadata"][k] for k in want} == want


def test_train_config_is_written_to_the_generated_path(make_config):
    cfg, on_disk = make_config(10, 1)
    assert on_disk["train_settings"]["epochs"] == cfg["train_settings"]["epochs"] == 10
    assert on_disk["logger"]["type"] == "FintrackLogger"


@pytest.mark.parametrize("epochs, milestone", [(1, 1), (2, 1), (3, 2), (10, 8), (200, 160)])
def test_train_config_lr_drop_at_80_percent_of_epochs_but_not_before_epoch_1(make_config, epochs, milestone):
    cfg, _ = make_config(epochs, 1)
    assert list(cfg["runner"]["scheduler"]["params"]["milestones"]) == [milestone]


def test_train_config_saves_one_snapshot_at_the_last_epoch(make_config):
    cfg, _ = make_config(3, 2)
    snaps = cfg["runner"]["snapshots"]
    assert (cfg["train_settings"]["batch_size"], snaps["save_epochs"], snaps["max_snapshots"]) == (2, 3, 1)


# -- batch size ----------------------------------------------------------------------------------------------------
def test_training_batch_size_is_one_on_cpu():
    assert finetune_dlc.training_batch_size("cpu", 2) == 1


@pytest.mark.parametrize("gb, expected", [(8.0, 1), (9.9, 1), (10.0, 2), (12.0, 2)])
def test_training_batch_size(monkeypatch, gb, expected):
    monkeypatch.setattr(finetune_dlc, "_cuda_total_memory_gb", lambda device: gb)
    assert finetune_dlc.training_batch_size("cuda:0", 2) == expected


# -- GPU end to end ------------------------------------------------------------------------------------------------
def _gpu_setup(tmp_path, base_info, base_package_dir):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    if not LAB_VIDEO.is_file():
        pytest.skip(f"lab video not found: {LAB_VIDEO}")
    predictor = Predictor(base_info, "cuda")
    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([LAB_VIDEO])
    with project.open_video(vid) as video:
        frames = [int(f) for f in np.linspace(0, video.n_frames - 1, 8)]
        poses = {f: Pose(xy=predictor.predict([video.frame(f)])[0].pose.xy.copy()) for f in frames}
    del predictor
    project.save_labels(vid, poses)
    for f in frames:
        project.set_review_decision(vid, f, "approved")
    write_model_package(
        tmp_path / "lib" / base_info.name, name=base_info.name, weights=base_package_dir / "weights.pt",
        config=base_package_dir / "pytorch_config.yaml", is_base=True, settings=dict(base_info.settings),
        training_data=base_info.training_data,
    )
    return project, ModelLibrary(tmp_path / "lib")


def _leftovers(library):
    return sorted(p.name for p in library.root.glob(".finetune-*"))


@pytest.mark.gpu
@pytest.mark.slow
def test_short_fine_tune_on_gpu(tmp_path, monkeypatch, base_info, base_package_dir):
    project, library = _gpu_setup(tmp_path, base_info, base_package_dir)
    monkeypatch.setitem(finetune.PRESET_EPOCHS["none"], "quick", 1)
    settings = FineTuneSettings(name="child", preset="quick", training_data="none")
    result = finetune.fine_tune(project, library.get(base_info.name), library, settings, device="cuda")
    got = (
        [m.name for m in library.list()],
        bool(np.isfinite(result.heldout_error_px) and np.isfinite(result.parent_heldout_error_px)),
        _leftovers(library),
    )
    assert got == ([base_info.name, "child"], True, [])


@pytest.mark.gpu
@pytest.mark.slow
def test_cancel_through_job_runner_on_gpu(tmp_path, base_info, base_package_dir):
    project, library = _gpu_setup(tmp_path, base_info, base_package_dir)
    settings = FineTuneSettings(name="child", preset="quick", training_data="none")
    runner = JobRunner()
    runner.submit(
        "Fine-tune", run_fine_tune, str(project.folder), base_info.name, str(library.root), settings, "cuda"
    )
    try:
        deadline = time.monotonic() + 900
        while (
            runner.status is JobStatus.RUNNING
            and not any(p.loss is not None for p in runner.progress_log)
            and time.monotonic() < deadline
        ):
            time.sleep(0.2)
        runner.cancel()
        status = runner.wait(300)
    finally:
        runner.shutdown(30)
    assert (status, [m.name for m in library.list()], _leftovers(library)) == (
        JobStatus.CANCELLED, [base_info.name], []
    )
