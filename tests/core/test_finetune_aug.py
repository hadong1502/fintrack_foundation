"""The zf_extra_aug patch (ticket #13 task 2 minor m4): the parent's extra augmentations reach DeepLabCut's transforms."""

from __future__ import annotations

import pytest

from fintrack.core import finetune_dlc

pytestmark = pytest.mark.model


def test_extra_aug_patch_adds_its_transforms(base_info, monkeypatch):
    import albumentations as A
    import deeplabcut.pose_estimation_pytorch.apis.train as dlc_train
    from deeplabcut.pose_estimation_pytorch.config import read_config_as_dict

    monkeypatch.setattr(dlc_train, "build_transforms", dlc_train.build_transforms)  # restore after the test
    cfg = read_config_as_dict(str(base_info.path / "pytorch_config.yaml"))
    augs = cfg["data"]["train"]
    assert augs.get("zf_extra_aug"), "the base package should carry zf_extra_aug"
    plain = {k: v for k, v in augs.items() if k != "zf_extra_aug"}

    finetune_dlc._install_extra_aug()
    with_extra = dlc_train.build_transforms(augs)
    without = dlc_train.build_transforms(plain)

    kinds = [type(t) for t in with_extra.transforms]
    assert len(with_extra.transforms) == len(without.transforms) + 3  # brightness/contrast, gamma, blur
    assert A.RandomBrightnessContrast in kinds and A.RandomGamma in kinds and A.OneOf in kinds
    assert A.OneOf not in [type(t) for t in without.transforms]
