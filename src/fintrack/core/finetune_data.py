"""Fine-tuning training data: temp roots and the labeled-data folders DeepLabCut trains from.

DeepLabCut reads images with cv2.imread, which fails on non-ASCII paths, so everything it reads sits under an ASCII temp
root with ASCII folder names. Nothing here imports deeplabcut: its pickle, h5 and yaml files are read directly.
"""

from __future__ import annotations

import os
import pickle
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import yaml

from fintrack.core.errors import ModelError
from fintrack.core.keypoints import KEYPOINTS
from fintrack.core.labels import COLLECTED_DATA, image_name, read_collected_data, write_collected_data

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


_MAX_ROOT_AGE_S = 48 * 3600
_PID_RE = re.compile(r"-(\d+)$")


def make_temp_root(library_root: Path) -> Path:
    """Create a fresh temp root: under the library when ASCII, else under the system temp dir; returns its path.

    Named <prefix><YYYYmmdd-HHMMSS>[-<n>]-<pid>; sweep_temp_roots reads the pid.
    """
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    parent, prefix = Path(library_root), TEMP_PREFIX
    if not _is_ascii(parent / f"{prefix}{stamp}"):
        parent, prefix = Path(tempfile.gettempdir()), _FALLBACK_PREFIX
        if not _is_ascii(parent / f"{prefix}{stamp}"):
            raise ModelError(
                "Fine-tuning needs an ASCII folder for its temporary files (DeepLabCut cannot read images from other "
                "paths); move the model library to a path with only plain letters and digits."
            )
    for n in range(1, 10_000):
        middle = "" if n == 1 else f"-{n}"
        root = parent / f"{prefix}{stamp}{middle}-{os.getpid()}"
        try:
            root.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        return root
    raise ModelError(f"Could not create a temporary folder under {parent}.")


def _pid_alive(pid: int) -> bool:
    """Whether a process with this id is running (never signals the process)."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5  # access denied: it exists
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _is_live_root(folder: Path, now: float) -> bool:
    match = _PID_RE.search(folder.name)
    if match is None:
        return False
    pid = int(match.group(1))
    if pid == os.getpid():
        return True
    try:
        young = now - folder.stat().st_mtime < _MAX_ROOT_AGE_S
    except OSError:
        return False
    return young and _pid_alive(pid)


def sweep_temp_roots(library_root: Path) -> list[Path]:
    """Remove stale temp roots left by a crashed fine-tune (best effort); the removed paths.

    A root is kept when its pid (the end of its name) is this process, or is alive and the root is under 48 h old.
    """
    from fintrack.core.models import _rmtree

    removed: list[Path] = []
    now = time.time()
    places = ((Path(library_root), f"{TEMP_PREFIX}*"), (Path(tempfile.gettempdir()), f"{_FALLBACK_PREFIX}*"))
    for parent, pattern in places:
        try:
            found = sorted(p for p in parent.glob(pattern) if p.is_dir())
        except OSError:
            continue
        for folder in found:
            if _is_live_root(folder, now):
                continue
            try:
                _rmtree(folder)
            except OSError:
                continue
            if not folder.exists():
                removed.append(folder)
    return removed


# data/ in the fintrack checkout (src/fintrack/core/ -> repository root). The downloadable model zip puts the full base
# training set there, so people who cloned fintrack need no setting.
CHECKOUT_DATA_DIR = Path(__file__).resolve().parents[3] / "data"


def default_full_set_dir(library: ModelLibrary) -> Path | None:
    """The base model's source project (its settings["source_project"]), if recorded.

    When that folder is not on this computer but a folder of the same name is in the checkout's data/ folder, that
    one is used instead.
    """
    base = next((m for m in library.list() if m.is_base), None)
    source = base.settings.get("source_project") if base is not None else None
    if not source:
        return None
    recorded = Path(source)
    if not recorded.is_dir():
        local = CHECKOUT_DATA_DIR / re.split(r"[\\/]", str(source).rstrip("\\/"))[-1]
        if local.is_dir():
            return local
    return recorded


def _documentation_pickles(folder: Path, shuffle: int | None = None) -> list[Path]:
    tail = "*.pickle" if shuffle is None else f"*shuffle{shuffle}.pickle"
    return sorted(folder.glob(f"training-datasets/iteration-*/UnaugmentedDataSet_*/Documentation_data-{tail}"))


_STALE_MESSAGE = "Full base training set is out of date: rebuild its training dataset."
_STALE_REASON = "out of date: rebuild its training dataset"
_count_cache: dict[tuple, int] = {}


def _locate(folder: Path, shuffle: int) -> tuple[Path, Path]:
    """(Documentation pickle, merged CollectedData h5) of one shuffle."""
    cfg = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8")) or {}
    candidates = _documentation_pickles(folder, shuffle)
    iteration = cfg.get("iteration")
    if iteration is not None:
        candidates = [p for p in candidates if p.parts[-3] == f"iteration-{iteration}"] or candidates
    if not candidates:
        raise ModelError(f"Full base training set unavailable: no training documentation for shuffle {shuffle}")
    doc = candidates[-1]
    merged_files = sorted(doc.parent.glob("CollectedData_*.h5"))
    if not merged_files:
        raise ModelError(f"Full base training set unavailable: no merged CollectedData in {doc.parent}")
    return doc, merged_files[0]


def _train_rows(folder: Path, shuffle: int) -> pd.DataFrame:
    """The merged-label rows the shuffle trains on, checked against the images its documentation lists."""
    doc, merged = _locate(folder, shuffle)
    try:
        with open(doc, "rb") as fh:
            data, train_idx, _test_idx, _fraction = pickle.load(fh)
        rows = pd.read_hdf(merged).iloc[list(train_idx)]
        listed = [tuple(str(part) for part in d["image"]) for d in data]
    except (pickle.UnpicklingError, EOFError, IndexError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ModelError(_STALE_MESSAGE) from exc  # corrupt documentation, or fewer merged rows than it lists
    if [tuple(str(part) for part in i) for i in rows.index] != listed:
        raise ModelError(_STALE_MESSAGE)
    return rows


def full_set_status(folder, shuffle: int | None = None) -> tuple[Path | None, str]:
    """(folder, "") when the DeepLabCut project can supply the full training set, else (None, reason).

    With a shuffle, also checks that its documentation still matches the merged labels.
    """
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
    if shuffle is not None:
        try:
            full_set_count(path, shuffle)
        except ModelError as exc:
            if str(exc) == _STALE_MESSAGE:
                return None, _STALE_REASON
            return None, str(exc).removeprefix("Full base training set unavailable: ")
    return path, ""


def full_set_count(folder: Path, shuffle: int) -> int:
    """Number of train rows of the shuffle (validated once, cached by file mtimes)."""
    folder = Path(folder).resolve()
    doc, merged = _locate(folder, shuffle)
    key = (str(folder), shuffle, doc.stat().st_mtime_ns, merged.stat().st_mtime_ns)
    if key not in _count_cache:
        _count_cache[key] = len(_train_rows(folder, shuffle))
    return _count_cache[key]


def full_set_frames(folder: Path, shuffle: int) -> pd.DataFrame:
    """Train rows of one shuffle of a DeepLabCut project, labels in the fintrack scorer.

    Index (absolute labeled-data path, folder, image); columns (fintrack, KEYPOINTS, x/y).
    ModelError when the documentation does not match the merged labels (a rebuilt or re-merged project).
    """
    folder = Path(folder).resolve()
    rows = _train_rows(folder, shuffle)
    scorer = rows.columns.get_level_values(0)[0]
    out = rows.loc[:, [(scorer, k, xy) for k in KEYPOINTS for xy in ("x", "y")]].astype(float)
    out.columns = pd.MultiIndex.from_product([["fintrack"], KEYPOINTS, ["x", "y"]], names=["scorer", "bodyparts", "coords"])
    labeled = str(folder / "labeled-data")
    out.index = pd.MultiIndex.from_tuples([(labeled, str(i[1]), str(i[2])) for i in rows.index])
    return out


_replay_cache: dict[tuple, int] = {}


def replay_frame_count(replay_dir: Path) -> int:
    """Rows of the replay set's CollectedData files (cached by file mtimes)."""
    files = sorted((Path(replay_dir) / "labeled-data").glob(f"*/{_LABELS_FILE}"))
    key = (str(replay_dir), tuple((f.parent.name, f.stat().st_mtime_ns) for f in files))
    if key not in _replay_cache:
        _replay_cache[key] = sum(len(pd.read_hdf(f)) for f in files)
    return _replay_cache[key]


def write_new_labels(
    project: Project, labels: Mapping[str, Mapping[int, Pose]], labeled_data: Path,
    cancel_check: Callable[[], None] | None = None,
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
            if cancel_check is not None:
                cancel_check()
            image = image_name(frame)
            shutil.copyfile(project.label_image_path(entry.video_id, frame), target / image)
            poses[image] = frames[frame]
            mapping[(entry.video_id, frame)] = (name, image)
        write_collected_data(target / _LABELS_FILE, poses)
    return mapping


def _link_or_copy(src: Path, dst: Path) -> None:
    """A hard link (no extra disk space) when the file system allows it, else a copy."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def write_repeats(
    labeled_data: Path, keys, repeat: int, cancel_check: Callable[[], None] | None = None
) -> list[str]:
    """Repeat labeled frames in training: each (folder, image) of `keys`, already under <labeled_data>/<folder> with
    its label, is also written to <folder>_r1 ... <folder>_r<repeat - 1> (image + CollectedData). DeepLabCut then uses
    it `repeat` times per epoch, each copy loaded and randomly augmented on its own. The new folder names."""
    labeled_data = Path(labeled_data)
    by_folder: dict[str, list[str]] = {}
    for folder, image in sorted(keys):
        by_folder.setdefault(str(folder), []).append(str(image))
    made: list[str] = []
    for folder, images in by_folder.items():
        poses = read_collected_data(labeled_data / folder / _LABELS_FILE)
        missing = [image for image in images if image not in poses]
        if missing:
            raise ValueError(f"{folder} has no label for {missing[0]}")
        for r in range(1, repeat):
            target = labeled_data / f"{folder}_r{r}"
            target.mkdir(parents=True, exist_ok=False)
            for image in images:
                if cancel_check is not None:
                    cancel_check()
                _link_or_copy(labeled_data / folder / image, target / image)
            write_collected_data(target / _LABELS_FILE, {image: poses[image] for image in images})
            made.append(target.name)
    return made


def _checked_copy(cancel_check: Callable[[], None] | None):
    def copy(src, dst):
        if cancel_check is not None:
            cancel_check()
        return shutil.copy2(src, dst)

    return copy


def write_replay(replay_dir: Path, labeled_data: Path, cancel_check: Callable[[], None] | None = None) -> int:
    """Copy the replay set's labeled-data folders as they are; the number of frames copied."""
    labeled_data = Path(labeled_data)
    count = 0
    for folder in sorted(p for p in (Path(replay_dir) / "labeled-data").iterdir() if p.is_dir()):
        target = labeled_data / folder.name
        shutil.copytree(folder, target, dirs_exist_ok=True, copy_function=_checked_copy(cancel_check))
        count += sum(1 for _ in target.glob("*.png"))
    return count


def write_full_set(frames: pd.DataFrame, labeled_data: Path, cancel_check: Callable[[], None] | None = None) -> int:
    """One CollectedData_fintrack.h5 per source folder; images stay where they are (absolute index paths)."""
    labeled_data = Path(labeled_data)
    folders = frames.index.get_level_values(1)
    for name in folders.unique():
        if cancel_check is not None:
            cancel_check()
        target = labeled_data / str(name)
        target.mkdir(parents=True, exist_ok=True)
        frames[folders == name].to_hdf(target / _LABELS_FILE, key=_H5_KEY, mode="w")
    return len(frames)
