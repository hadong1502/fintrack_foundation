"""Round-2 R2-2 with real DeepLabCut on the CPU (no training): repeated new labels in the train split.

write_repeats(labeled_data, keys, k) copies each (folder, image) of `keys` into <folder>_r1 ... <folder>_r<k-1>; after
build_dlc_project + create_dataset, DeepLabCut's train split (the documentation pickle that DLCLoader.load_split reads)
must hold each repeated label k times (counted by source folder and image), every other train frame once, and no
held-out frame. DeepLabCut's training loader must keep the copies (one dataset item per copy), and every copy must be
transformed at random on its own (the parent's augmentation, as the training run builds it).
(Repeating a train index instead is not possible: DeepLabCut 3.0.0rc3's metadata requires strictly ascending indices.)

Project: fake replay layout, 2 folders x 6 frames (r0, r1; img000-img005). Held out: the 5 HELDOUT keys of
test_finetune_dlc. Repeated: 3 of the 7 train keys, 4 times each -> 3 * 4 + 4 = 16 train rows.
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import pickle
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from finetune_fakes import fake_replay

from fintrack.core import finetune_dlc
from fintrack.core.finetune_data import write_repeats

pytestmark = pytest.mark.model

HELDOUT = {("r0", "img001.png"), ("r0", "img004.png"), ("r1", "img000.png"), ("r1", "img002.png"), ("r1", "img005.png")}
REPEATED = {("r0", "img000.png"), ("r0", "img003.png"), ("r1", "img004.png")}
OTHER_TRAIN = {("r0", "img002.png"), ("r0", "img005.png"), ("r1", "img001.png"), ("r1", "img003.png")}
REPEAT = 4


@pytest.fixture(scope="module")
def weighted_project(tmp_path_factory):
    root = tmp_path_factory.mktemp("dlcweight") / "proj"
    fake_replay(root, n_folders=2, per_folder=6)
    copies = write_repeats(root / "labeled-data", REPEATED, REPEAT)
    config = finetune_dlc.build_dlc_project(root, ["r0", "r1", *copies])
    generated = finetune_dlc.create_dataset(config, set(HELDOUT))
    return root, config, generated


def _documentation(root):
    (pkl,) = (root / "training-datasets").rglob("Documentation_data-*.pickle")
    (merged_file,) = pkl.parent.glob("CollectedData_*.h5")
    with open(pkl, "rb") as fh:
        _data, train_idx, test_idx, _fraction = pickle.load(fh)
    keys = [(i[1].split("_r")[0], i[2]) for i in pd.read_hdf(merged_file).index]  # a copy counts as its source
    return [keys[i] for i in train_idx], [keys[i] for i in test_idx]


def test_train_split_holds_each_repeated_label_k_times(weighted_project):
    train, _test = _documentation(weighted_project[0])
    counts = Counter(train)
    assert ({k: counts[k] for k in REPEATED}, {k: counts[k] for k in OTHER_TRAIN}) == (
        {k: REPEAT for k in REPEATED},
        {k: 1 for k in OTHER_TRAIN},
    )


def test_train_split_has_no_heldout_frame_and_test_is_the_heldout(weighted_project):
    train, test = _documentation(weighted_project[0])
    assert (set(train) & HELDOUT, sorted(test)) == (set(), sorted(HELDOUT))


def _source(file_name: str) -> tuple[str, str]:
    folder, image = file_name.replace("\\", "/").split("/")[-2:]
    return folder.split("_r")[0], image


def _train_dataset(config, transform=None):
    from deeplabcut.pose_estimation_pytorch.data import DLCLoader
    from deeplabcut.pose_estimation_pytorch.task import Task

    loader = DLCLoader(str(config), trainset_index=0, shuffle=finetune_dlc.SHUFFLE)
    return loader.create_dataset(transform=transform, mode="train", task=Task.BOTTOM_UP)


def test_deeplabcut_training_loader_keeps_the_copies(weighted_project):
    dataset = _train_dataset(weighted_project[1])
    paths = Counter(_source(img["file_name"]) for img in dataset.images)
    assert (len(dataset), {k: paths[k] for k in REPEATED}) == (3 * REPEAT + 4, {k: REPEAT for k in REPEATED})


def test_each_copy_is_augmented_on_its_own(weighted_project, base_info):
    """The copies of one label go through the parent's random augmentation (affine, noise, zf_extra_aug) separately:
    the images DeepLabCut hands to training differ between copies (a cache would make them equal)."""
    import deeplabcut.pose_estimation_pytorch.apis.train as dlc_train

    _root, config, generated = weighted_project
    cfg = finetune_dlc.write_train_config(generated, base_info, epochs=1, batch_size=1)
    finetune_dlc._install_extra_aug()  # what finetune_dlc.train does before training
    dataset = _train_dataset(config, dlc_train.build_transforms(cfg["data"]["train"]))
    key = sorted(REPEATED)[0]
    copies = [i for i, img in enumerate(dataset.images) if _source(img["file_name"]) == key]
    images = [np.asarray(dataset[i]["image"]) for i in copies]
    assert len(copies) == REPEAT
    assert any(not np.array_equal(images[0], other) for other in images[1:])
