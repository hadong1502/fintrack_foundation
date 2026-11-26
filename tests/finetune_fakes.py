"""Builders shared by the fine-tune tests (ticket #13): labeled projects, a tiny fake DeepLabCut project, a fake library.

Fake DeepLabCut project layout (copied from a real project, see #13 research Q7):
  config.yaml                      Task / scorer / date / TrainingFraction / iteration
  labeled-data/<folder>/img*.png   + CollectedData_zfpose.h5 per folder
  training-datasets/iteration-0/UnaugmentedDataSet_<Task><date>/
      CollectedData_zfpose.h5                       merged labels, index ("labeled-data", folder, img)
      Documentation_data-<Task>_<pct>shuffle<k>.pickle   (data, train_idx, test_idx, fraction)
Global frame i (0-based over all folders) has keypoint k at (i + k, 2 * i + k), see `expected_xy`.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from synthetic import write_avi

from fintrack.core import (
    KEYPOINTS,
    ModelLibrary,
    Pose,
    Project,
    write_collected_data,
    write_model_package,
)

TASK, DATE, SCORER = "fake", "Jan01", "zfpose"
SHUFFLE = 4
PCT = 67  # file-name percentage of the train fraction 0.67
_COLUMNS = pd.MultiIndex.from_product([[SCORER], KEYPOINTS, ["x", "y"]], names=["scorer", "bodyparts", "coords"])


def expected_xy(i: int) -> np.ndarray:
    """(12, 2) coordinates of global frame i in the fake DeepLabCut project."""
    k = np.arange(len(KEYPOINTS), dtype=float)
    return np.stack([i + k, 2 * i + k], axis=1)


def write_png(path: Path, value: int, size=(32, 24)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), np.full((size[1], size[0], 3), value % 256, np.uint8))
    assert ok


def fake_dlc_project(root: Path, n_folders: int = 2, per_folder: int = 3, train_idx=(0, 2, 3, 5)) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.yaml").write_text(
        f"Task: {TASK}\nscorer: {SCORER}\ndate: {DATE}\nTrainingFraction:\n- 0.67\niteration: 0\n", encoding="utf-8"
    )
    rows, index = [], []
    i = 0
    for f in range(n_folders):
        folder = f"f{f}"
        local = []
        for _ in range(per_folder):
            name = f"img{i:03d}.png"
            write_png(root / "labeled-data" / folder / name, 40 + i)
            local.append((i, name))
            rows.append(expected_xy(i).reshape(-1))
            index.append(("labeled-data", folder, name))
            i += 1
        sub = pd.DataFrame(
            [expected_xy(g).reshape(-1) for g, _ in local],
            index=pd.MultiIndex.from_tuples([("labeled-data", folder, n) for _, n in local]),
            columns=_COLUMNS,
        )
        sub.to_hdf(root / "labeled-data" / folder / f"CollectedData_{SCORER}.h5", key="df_with_missing", mode="w")
    merged = pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(index), columns=_COLUMNS)
    ds = root / "training-datasets" / "iteration-0" / f"UnaugmentedDataSet_{TASK}{DATE}"
    ds.mkdir(parents=True)
    merged.to_hdf(ds / f"CollectedData_{SCORER}.h5", key="df_with_missing", mode="w")
    test_idx = [g for g in range(len(index)) if g not in set(train_idx)]
    data = [{"image": index[g], "size": (3, 24, 32), "joints": {}} for g in train_idx]
    with open(ds / f"Documentation_data-{TASK}_{PCT}shuffle{SHUFFLE}.pickle", "wb") as fh:
        pickle.dump((data, list(train_idx), test_idx, PCT / 100), fh)
    return root


def fake_replay(dest: Path, n_folders: int = 2, per_folder: int = 3) -> Path:
    """A replay set laid out like the real base package's: <dest>/labeled-data/<folder>/{img*.png, CollectedData_fintrack.h5}."""
    dest = Path(dest)
    for f in range(n_folders):
        folder = dest / "labeled-data" / f"r{f}"
        poses = {}
        for j in range(per_folder):
            name = f"img{j:03d}.png"
            write_png(folder / name, 100 + 10 * f + j)
            poses[name] = Pose(xy=expected_xy(10 * f + j))
        write_collected_data(folder / "CollectedData_fintrack.h5", poses)
    return dest


def make_library(tmp_path: Path, *, source_project: Path | None = None, replay: bool = True) -> ModelLibrary:
    """Library with one base model "base" (dummy weights/config), optionally with a 2 x 3 replay set."""
    weights = tmp_path / "w.pt"
    config = tmp_path / "c.yaml"
    weights.write_bytes(b"w")
    config.write_text("x: 1\n")
    settings = {"shuffle": SHUFFLE}
    if source_project is not None:
        settings["source_project"] = str(source_project)
    write_model_package(
        tmp_path / "lib" / "base", name="base", weights=weights, config=config, is_base=True, settings=settings,
        training_data="fake base", replay_dir=fake_replay(tmp_path / "replay_src") if replay else None,
    )
    return ModelLibrary(tmp_path / "lib")


def labeled_pose(v: int, frame: int) -> Pose:
    xy = np.full((len(KEYPOINTS), 2), np.nan)
    for k in range(len(KEYPOINTS)):
        xy[k] = (5 + frame + k + 100 * v, 8 + k)
    return Pose(xy=xy)


def labeled_project(tmp_path: Path, counts=(12,), approve=True, folder: str = "proj"):
    """Project with one 20-frame video per entry of `counts`, labeled on frames 0..count-1 (all approved by default).

    Returns (project, [video ids]).
    """
    project = Project.create(tmp_path / folder)
    ids = project.add_videos([write_avi(tmp_path / f"v{v}.avi", n=20) for v in range(len(counts))])
    for v, (vid, n) in enumerate(zip(ids, counts)):
        project.save_labels(vid, {f: labeled_pose(v, f) for f in range(n)})
        if approve:
            for f in range(n):
                project.set_review_decision(vid, f, "approved")
    return project, ids


def snapshot(folder: Path) -> dict[str, tuple[int, int]]:
    """Every file under `folder` -> (size, mtime_ns), to prove nothing was written."""
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(Path(folder).rglob("*")) if p.is_file()}
