"""A tiny fake DeepLabCut project in the real zf_foundation layout, for the base package builder tests.

Three setups (raw names AX_1280x960, fish_236x248, headfixed_640x512), 20 train rows and 2 test rows each, 8x8 PNG
frames. The headfixed setup has NaN for tail1..tail9. Test rows sit in the middle of each setup's rows, so train and
test indices are real positions into the h5, not a prefix split.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from fintrack.core import KEYPOINTS

TASK = "zf_foundation"
DATE = "2026-11-19"
SCORER = "zfpose"
MODEL_DIR_NAME = f"{TASK}{DATE}-trainset97shuffle4"
RAW_SETUPS = ("AX_1280x960", "fish_236x248", "headfixed_640x512")
TRAIN_PER_SETUP = 20
TEST_PER_SETUP = 2


@dataclass
class FakeProject:
    root: Path
    train: list[tuple[str, str]] = field(default_factory=list)  # (folder, image) of train rows
    test: list[tuple[str, str]] = field(default_factory=list)
    raw_setup_of: dict[tuple[str, str], str] = field(default_factory=dict)


def _write_png(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", np.full((8, 8, 3), value, dtype=np.uint8))
    assert ok
    buf.tofile(str(path))


def make_fake_project(root: Path) -> FakeProject:
    """Write the fake project into `root` (created) and describe it."""
    root.mkdir(parents=True)
    fake = FakeProject(root=root)
    rows: list[tuple[str, str, str, bool]] = []  # folder, image, raw setup, is_test
    for s, raw in enumerate(RAW_SETUPS):
        folder = f"vid{s}_{raw}"
        for k in range(TRAIN_PER_SETUP + TEST_PER_SETUP):
            is_test = TRAIN_PER_SETUP // 2 <= k < TRAIN_PER_SETUP // 2 + TEST_PER_SETUP
            rows.append((folder, f"img{k:03d}.png", raw, is_test))

    (root / "config.yaml").write_text(
        "Task: zf_foundation\n"
        f"date: '{DATE}'\n"
        f"scorer: {SCORER}\n"
        "bodyparts:\n" + "".join(f"- {b}\n" for b in KEYPOINTS)
        + "TrainingFraction:\n- 0.5\n- 0.8\n- 0.9\n- 0.97\n",
        encoding="utf-8",
    )

    model = root / "dlc-models-pytorch" / "iteration-0" / MODEL_DIR_NAME / "train"
    model.mkdir(parents=True)
    (model / "snapshot-012.pt").write_bytes(b"fake weights")
    (model / "pytorch_config.yaml").write_text("method: bu\nnet_type: fake\n", encoding="utf-8")

    rng = np.random.default_rng(1)
    data = rng.uniform(0, 8, size=(len(rows), 2 * len(KEYPOINTS)))
    for i, row in enumerate(rows):
        if row[2] == "headfixed_640x512":
            for j, kp in enumerate(KEYPOINTS):
                if kp.startswith("tail"):
                    data[i, 2 * j: 2 * j + 2] = np.nan
    columns = pd.MultiIndex.from_product(
        [[SCORER], list(KEYPOINTS), ["x", "y"]], names=["scorer", "bodyparts", "coords"]
    )
    index = pd.MultiIndex.from_tuples([("labeled-data", r[0], r[1]) for r in rows])
    df = pd.DataFrame(data, index=index, columns=columns)

    ds = root / "training-datasets" / "iteration-0" / f"UnaugmentedDataSet_{TASK}{DATE}"
    ds.mkdir(parents=True)
    df.to_hdf(ds / f"CollectedData_{SCORER}.h5", key="df_with_missing", mode="w")
    train_idx = [i for i, r in enumerate(rows) if not r[3]]
    test_idx = [i for i, r in enumerate(rows) if r[3]]
    with open(ds / f"Documentation_data-{TASK}_97shuffle4.pickle", "wb") as fh:
        pickle.dump([[], train_idx, test_idx, 0.97], fh)

    pd.DataFrame(
        {"folder": [r[0] for r in rows], "image": [r[1] for r in rows], "setup": [r[2] for r in rows]}
    ).to_csv(root / "label_provenance.csv", index=False)

    for n, (folder, image, raw, is_test) in enumerate(rows):
        _write_png(root / "labeled-data" / folder / image, 10 + n)
        (fake.test if is_test else fake.train).append((folder, image))
        fake.raw_setup_of[(folder, image)] = raw
    return fake
