"""Fine-tuning training data: temp roots and the labeled-data folders DeepLabCut trains from.

DeepLabCut reads images with cv2.imread, which fails on non-ASCII paths, so everything it reads sits under an ASCII temp
root with ASCII folder names. Nothing here imports deeplabcut: its pickle, h5 and yaml files are read directly.
"""

from __future__ import annotations

import os
import pickle
import shutil
import tempfile
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import yaml

from fintrack.core.errors import ModelError
from fintrack.core.keypoints import KEYPOINTS
from fintrack.core.labels import COLLECTED_DATA, image_name, write_collected_data

if TYPE_CHECKING:
    from fintrack.core.models import ModelLibrary
    from fintrack.core.project import Project
    from fintrack.core.types import Pose

TEMP_PREFIX = ".finetune-"
_FALLBACK_PREFIX = "fintrack-finetune-"
_H5_KEY = "df_with_missing"
_LABELS_FILE = f"{COLLECTED_DATA}.h5"


def _is_ascii(path: object) -> bool:
    return str(path).isascii()


def make_temp_root(library_root: Path) -> Path:
    """A fresh (not yet created) temp root path: under the library when ASCII, else under the system temp dir."""
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}"
    primary = Path(library_root) / f"{TEMP_PREFIX}{stamp}"
    if _is_ascii(primary):
        return primary
    fallback = Path(tempfile.gettempdir()) / f"{_FALLBACK_PREFIX}{stamp}"
    if _is_ascii(fallback):
        return fallback
    raise ModelError(
        "Fine-tuning needs an ASCII folder for its temporary files (DeepLabCut cannot read images from other paths); "
        "move the model library to a path with only plain letters and digits."
    )


def sweep_temp_roots(library_root: Path) -> list[Path]:
    """Remove stale temp roots left by a crashed fine-tune (best effort); the removed paths."""
    from fintrack.core.models import _rmtree

    removed: list[Path] = []
    places = ((Path(library_root), f"{TEMP_PREFIX}*"), (Path(tempfile.gettempdir()), f"{_FALLBACK_PREFIX}*"))
    for parent, pattern in places:
        try:
            found = sorted(p for p in parent.glob(pattern) if p.is_dir())
        except OSError:
            continue
        for folder in found:
            try:
                _rmtree(folder)
            except OSError:
                continue
            if not folder.exists():
                removed.append(folder)
    return removed


def default_full_set_dir(library: ModelLibrary) -> Path | None:
    """The base model's source project (its settings["source_project"]), if recorded."""
    base = next((m for m in library.list() if m.is_base), None)
    source = base.settings.get("source_project") if base is not None else None
    return Path(source) if source else None


def _documentation_pickles(folder: Path, shuffle: int | None = None) -> list[Path]:
    tail = "*.pickle" if shuffle is None else f"*shuffle{shuffle}.pickle"
    return sorted(folder.glob(f"training-datasets/iteration-*/UnaugmentedDataSet_*/Documentation_data-{tail}"))


def full_set_status(folder) -> tuple[Path | None, str]:
    """(folder, "") when the DeepLabCut project can supply the full training set, else (None, reason)."""
    if folder is None or str(folder) == "":
        return None, "no folder set"
    path = Path(folder)
    if not path.is_dir():
        return None, f"folder not found: {path}"
    if not _is_ascii(path):
        return None, "path must be ASCII"
    if not (path / "config.yaml").is_file():
        return None, "missing config.yaml"
    if not (path / "labeled-data").is_dir():
        return None, "missing labeled-data folder"
    if not _documentation_pickles(path):
        return None, "missing training documentation (Documentation_data-*.pickle)"
    return path, ""


def full_set_frames(folder: Path, shuffle: int) -> pd.DataFrame:
    """Train rows of one shuffle of a DeepLabCut project, labels in the fintrack scorer.

    Index (absolute labeled-data path, folder, image); columns (fintrack, KEYPOINTS, x/y).
    """
    folder = Path(folder)
    cfg = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8")) or {}
    candidates = _documentation_pickles(folder, shuffle)
    iteration = cfg.get("iteration")
    if iteration is not None:
        candidates = [p for p in candidates if p.parts[-3] == f"iteration-{iteration}"] or candidates
    if not candidates:
        raise ModelError(f"Full base training set unavailable: no training documentation for shuffle {shuffle}")
    doc = candidates[-1]
    with open(doc, "rb") as fh:
        _data, train_idx, _test_idx, _fraction = pickle.load(fh)
    merged_files = sorted(doc.parent.glob("CollectedData_*.h5"))
    if not merged_files:
        raise ModelError(f"Full base training set unavailable: no merged CollectedData in {doc.parent}")
    rows = pd.read_hdf(merged_files[0]).iloc[list(train_idx)]
    scorer = rows.columns.get_level_values(0)[0]
    out = rows.loc[:, [(scorer, k, xy) for k in KEYPOINTS for xy in ("x", "y")]].astype(float)
    out.columns = pd.MultiIndex.from_product([["fintrack"], KEYPOINTS, ["x", "y"]], names=["scorer", "bodyparts", "coords"])
    labeled = str(folder / "labeled-data")
    out.index = pd.MultiIndex.from_tuples([(labeled, str(i[1]), str(i[2])) for i in rows.index])
    return out


def write_new_labels(
    project: Project, labels: Mapping[str, Mapping[int, Pose]], labeled_data: Path
) -> dict[tuple[str, int], tuple[str, str]]:
    """Copy the label PNGs into <labeled_data>/new000, new001, ... (project video order) with their labels."""
    labeled_data = Path(labeled_data)
    mapping: dict[tuple[str, int], tuple[str, str]] = {}
    n = 0
    for entry in project.videos():
        frames = labels.get(entry.video_id)
        if not frames:
            continue
        name = f"new{n:03d}"
        n += 1
        target = labeled_data / name
        target.mkdir(parents=True, exist_ok=True)
        poses = {}
        for frame in sorted(frames):
            image = image_name(frame)
            shutil.copyfile(project.label_image_path(entry.video_id, frame), target / image)
            poses[image] = frames[frame]
            mapping[(entry.video_id, frame)] = (name, image)
        write_collected_data(target / _LABELS_FILE, poses)
    return mapping


def write_replay(replay_dir: Path, labeled_data: Path) -> int:
    """Copy the replay set's labeled-data folders as they are; the number of frames copied."""
    labeled_data = Path(labeled_data)
    count = 0
    for folder in sorted(p for p in (Path(replay_dir) / "labeled-data").iterdir() if p.is_dir()):
        target = labeled_data / folder.name
        shutil.copytree(folder, target, dirs_exist_ok=True)
        count += sum(1 for _ in target.glob("*.png"))
    return count


def write_full_set(frames: pd.DataFrame, labeled_data: Path) -> int:
    """One CollectedData_fintrack.h5 per source folder; images stay where they are (absolute index paths)."""
    labeled_data = Path(labeled_data)
    folders = frames.index.get_level_values(1)
    for name in folders.unique():
        target = labeled_data / str(name)
        target.mkdir(parents=True, exist_ok=True)
        frames[folders == name].to_hdf(target / _LABELS_FILE, key=_H5_KEY, mode="w")
    return len(frames)
