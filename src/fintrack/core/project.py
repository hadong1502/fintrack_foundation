"""Project: a folder holding videos (paths), recipes, frame selections, labels, review decisions and run history."""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import socket
import tempfile
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from fintrack import __version__
from .errors import ProjectError, ProjectLockedError, VideoError
from .video import VIDEO_EXTENSIONS, VideoSource

if TYPE_CHECKING:
    from fintrack.core.annotate import AnnotationSettings
    from fintrack.core.kinematics import KinematicsState
    from fintrack.core.recipe import AdjustmentRecipe
    from fintrack.core.types import Pose

PROJECT_SCHEMA_VERSION: int = 1
PROJECT_FILE = "fintrack_project.json"
REVIEW_DECISIONS = ("approved", "relabel", "rejected")
_PROJECT_LEVEL_SECTIONS = frozenset({"annotation_settings"})  # top-level dicts not keyed by video id
REMOVED_LABELS_PREFIX = "_removed-"  # labels/_removed-<id>-<YYYYmmdd-HHMMSS>: a removed video's labels, never read
_REPLACE_TRIES = 6  # os.replace tries on PermissionError, as in ModelLibrary._move_in
_REPLACE_DELAY_S = 0.2  # doubles after every failed try


@dataclass(frozen=True)
class VideoEntry:
    video_id: str  # stable id, file stem made unique within the project
    path: Path
    missing: bool  # file not found at open time
    n_frames: int = 0  # recorded when the video is added
    fps: float = 0.0
    width: int = 0
    height: int = 0


class Project:
    folder: Path
    name: str

    def __init__(self, folder: Path, data: dict):
        self.folder = folder
        self._data = data
        self.name = data["name"]
        self._lock_key: str | None = None  # set while this instance holds the project lock

    @classmethod
    def create(cls, folder: str | os.PathLike, name: str | None = None) -> Project:
        """ProjectError if the folder already holds a project."""
        folder = Path(folder)
        file = folder / PROJECT_FILE
        if file.exists():
            raise ProjectError(f"A project already exists here: {file}")
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ProjectError(f"Cannot create project folder {folder}: {exc}") from exc
        data = {
            "schema_version": PROJECT_SCHEMA_VERSION,
            "app_version": __version__,
            "name": name if name is not None else folder.resolve().name,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "videos": [],
        }
        project = cls(folder, data)
        project.save()
        project._lock_key = _acquire_lock(folder)
        return project

    @classmethod
    def open(cls, folder: str | os.PathLike, *, lock: bool = True) -> Project:
        """ProjectError if the folder is not a project or has a newer schema."""
        folder = Path(folder)
        file = folder / PROJECT_FILE
        try:
            text = file.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ProjectError(f"Project file is not valid UTF-8 text: {file} ({exc})") from exc
        except FileNotFoundError:
            raise ProjectError(f"Not a fintrack project (file not found): {file}") from None
        except OSError as exc:
            raise ProjectError(f"Cannot read project file {file}: {exc}") from exc
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise ProjectError(f"Project file is not valid JSON: {file} ({exc})") from exc
        if not isinstance(data, dict) or "schema_version" not in data:
            raise ProjectError(f"Not a fintrack project file (no schema_version): {file}")
        version = data["schema_version"]
        if not isinstance(version, int) or isinstance(version, bool):
            raise ProjectError(f"Invalid schema_version in project file: {file}")
        if version > PROJECT_SCHEMA_VERSION:
            raise ProjectError(
                f"This project was made by a newer fintrack (schema {version}, this version reads "
                f"{PROJECT_SCHEMA_VERSION}): {file}"
            )
        data.setdefault("name", folder.resolve().name)
        if not isinstance(data.get("videos"), list):
            data["videos"] = []
        project = cls(folder, data)
        if lock:
            project._lock_key = _acquire_lock(folder)
        return project

    def close(self) -> None:
        """Release this instance's hold on the project lock (idempotent). The object stays usable."""
        key, self._lock_key = self._lock_key, None
        if key is not None:
            _release_lock(key)

    def save(self) -> None:
        self._data["name"] = self.name
        file = self.folder / PROJECT_FILE
        fd, tmp = tempfile.mkstemp(dir=self.folder, prefix=PROJECT_FILE + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self._data, fh, indent=2, ensure_ascii=False)
            _replace_with_retry(tmp, file)
        except OSError as exc:
            Path(tmp).unlink(missing_ok=True)
            raise ProjectError(f"Cannot save project file {file}: {exc}") from exc
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def _raw(self, video_id: str) -> dict:
        for rec in self._data["videos"]:
            if rec["video_id"] == video_id:
                return rec
        raise KeyError(video_id)

    @staticmethod
    def _entry(rec: dict) -> VideoEntry:
        path = Path(rec["path"])
        return VideoEntry(
            video_id=rec["video_id"],
            path=path,
            missing=not path.exists(),
            n_frames=int(rec.get("n_frames", 0)),
            fps=float(rec.get("fps", 0.0)),
            width=int(rec.get("width", 0)),
            height=int(rec.get("height", 0)),
        )

    @staticmethod
    def _checked_metadata(path: Path) -> dict:
        """Resolved-path validation plus metadata; VideoError naming the path on any failure."""
        if not path.is_file():
            raise VideoError(f"Video not found: {path}")
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            raise VideoError(f"Unsupported video type: {path} (supported: {', '.join(VIDEO_EXTENSIONS)})")
        with VideoSource(path) as src:
            return {
                "path": str(path),
                "n_frames": int(src.n_frames),
                "fps": float(src.fps),
                "width": int(src.width),
                "height": int(src.height),
            }

    def videos(self) -> list[VideoEntry]:
        return [self._entry(r) for r in self._data["videos"]]

    def video(self, video_id: str) -> VideoEntry:
        return self._entry(self._raw(video_id))

    def add_videos(self, paths: Iterable[str | os.PathLike]) -> list[str]:
        """Returns the video_ids; skips duplicates."""
        known = {os.path.normcase(r["path"]) for r in self._data["videos"]}
        ids = {r["video_id"] for r in self._data["videos"]}
        staged: list[dict] = []
        for raw in paths:
            path = Path(raw).resolve()
            key = os.path.normcase(str(path))
            if key in known:
                continue
            rec = self._checked_metadata(path)
            known.add(key)
            stem = path.stem
            vid, n = stem, 2
            while vid in ids:
                vid = f"{stem}_{n}"
                n += 1
            ids.add(vid)
            staged.append({"video_id": vid, **rec})
        if staged:
            self._data["videos"].extend(staged)
            self._changed()
        return [r["video_id"] for r in staged]

    def remove_video(self, video_id: str) -> None:
        """Forget the video and its recipe, frame selection and review decisions. Its labels folder is kept on disk as
        labels/_removed-<id>-<YYYYmmdd-HHMMSS>, so a later video that gets the same id starts without labels."""
        rec = self._raw(video_id)
        folder = self._labels_dir(video_id)
        if folder.exists():
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            target = folder.with_name(f"{REMOVED_LABELS_PREFIX}{video_id}-{stamp}")
            n = 2
            while target.exists():
                target = folder.with_name(f"{REMOVED_LABELS_PREFIX}{video_id}-{stamp}-{n}")
                n += 1
            try:
                os.replace(folder, target)
            except OSError as exc:
                raise ProjectError(f"Cannot remove {video_id}: its labels folder {folder} is in use ({exc})") from exc
        self._data["videos"].remove(rec)
        for key, value in self._data.items():
            if key not in _PROJECT_LEVEL_SECTIONS and isinstance(value, dict):
                value.pop(video_id, None)
        self._changed()

    def relink_video(self, video_id: str, new_path: str | os.PathLike) -> None:
        rec = self._raw(video_id)
        rec.update(self._checked_metadata(Path(new_path).resolve()))
        self._changed()

    def open_video(self, video_id: str) -> VideoSource:
        path = Path(self._raw(video_id)["path"])
        if not path.exists():
            raise VideoError(f"Video not found: {path}. Use Relocate to point to its new location.")
        return VideoSource(path)

    def _section(self, name: str) -> dict:
        return self._data.setdefault(name, {})

    def _changed(self) -> None:
        self.save()

    def recipe(self, video_id: str) -> AdjustmentRecipe:
        """The video's recipe; identity if unset."""
        from fintrack.core.recipe import AdjustmentRecipe

        self._raw(video_id)
        stored = self._section("recipes").get(video_id)
        return AdjustmentRecipe() if stored is None else AdjustmentRecipe.from_dict(stored)

    def set_recipe(self, video_ids: Iterable[str], recipe: AdjustmentRecipe) -> None:
        """Store `recipe` for every id (all ids are checked first; an unknown one raises KeyError, nothing changes)."""
        ids = list(video_ids)
        for video_id in ids:
            self._raw(video_id)
        recipes = self._section("recipes")
        for video_id in ids:
            recipes[video_id] = recipe.to_dict()
        self._changed()

    def background(self, video_id: str) -> np.ndarray:
        """The motion-view background, computed once and cached in the project."""
        from fintrack.core.recipe import compute_background

        path = str(Path(self._raw(video_id)["path"]))
        entry = self._section("backgrounds").get(video_id)
        if entry is not None and entry.get("source") == path:
            file = self.folder / entry["file"]
            if file.is_file():
                try:
                    with open(file, "rb") as fh:
                        return np.load(fh)
                except (OSError, ValueError):
                    pass  # unreadable cache: recompute
        with self.open_video(video_id) as video:
            background = compute_background(video, 50)
        rel = f"backgrounds/{video_id}.npy"
        (self.folder / "backgrounds").mkdir(exist_ok=True)
        with open(self.folder / rel, "wb") as fh:
            np.save(fh, background)
        self._section("backgrounds")[video_id] = {"file": rel, "source": path}
        self._changed()
        return background

    def frame_selection(self, video_id: str) -> list[int]:
        """Chosen frames, sorted and unique."""
        self._raw(video_id)
        return list(self._section("frame_selection").get(video_id, {}).get("frames", []))

    def set_frame_selection(self, video_id: str, frames: Iterable[int]) -> None:
        """Replace the selection. Frames that were already marked keep their mark; new ones are marked manual."""
        self.add_frames(video_id, frames, "manual", replace=True)

    def frame_marks(self, video_id: str) -> dict[int, str]:
        """frame -> "manual" | "auto" for every chosen frame, in frame order."""
        auto = set(self._section("frame_selection").get(video_id, {}).get("auto", []))
        return {f: ("auto" if f in auto else "manual") for f in self.frame_selection(video_id)}

    def add_frames(self, video_id: str, frames: Iterable[int], mark: str = "manual", replace: bool = False) -> None:
        """Add frames marked `mark` ("manual" or "auto") to the selection; an already chosen frame keeps its mark.

        With replace=True the selection becomes exactly `frames` (existing marks kept, new frames get `mark`).
        """
        if mark not in ("manual", "auto"):
            raise ValueError(f"mark must be 'manual' or 'auto', got {mark!r}")
        self._raw(video_id)
        new = {int(f) for f in frames}
        old = self.frame_marks(video_id)
        keep = new if replace else new | set(old)
        marks = {f: old.get(f, mark) for f in keep}
        self._section("frame_selection")[video_id] = {
            "frames": sorted(marks),
            "auto": sorted(f for f, m in marks.items() if m == "auto"),
        }
        self._changed()

    def annotation_settings(self) -> AnnotationSettings:
        """The saved annotation settings; the user's default annotation settings (settings.json) if unset."""
        from fintrack.core.annotate import AnnotationSettings  # lazy: annotate imports project-side types
        from fintrack.core.filters import validate_filters
        from fintrack.core.settings import load_settings

        raw = self._data.get("annotation_settings")
        if not raw or not isinstance(raw, dict):
            return load_settings().default_annotation
        try:
            settings = AnnotationSettings.from_dict(raw)
            validate_filters(settings.filters)  # out-of-range hand edits count as corrupt
            return settings
        except (TypeError, ValueError, AttributeError):
            return load_settings().default_annotation

    def kinematics_state(self) -> KinematicsState:
        """The saved Kinematics tab state; the default variable set and no pose files if unset. A corrupt section
        never raises: unreadable parts fall back to their defaults (see ``kinematics_state_error``)."""
        return self._read_kinematics_state()[0]

    def kinematics_state_error(self) -> str | None:
        """A one-line message when the saved Kinematics section was (partly) unreadable, else None."""
        return self._read_kinematics_state()[1]

    def _read_kinematics_state(self) -> tuple[KinematicsState, str | None]:
        from fintrack.core.kinematics import KinematicsState, PoseFileEntry, VariableSet

        raw = self._data.get("kinematics")
        if raw is None:
            return KinematicsState(VariableSet.default()), None
        problem = "The Kinematics settings in the project file were partly unreadable; using the defaults for those."
        if not isinstance(raw, dict):
            return KinematicsState(VariableSet.default()), problem
        bad = False
        try:
            defs = raw["variable_set"]["definitions"]
            if not isinstance(defs, list) or not all(isinstance(x, dict) and isinstance(x.get("text"), str)
                                                     for x in defs):
                raise TypeError("definitions")
            variable_set = VariableSet.from_dict(raw["variable_set"])
        except (KeyError, TypeError, ValueError, AttributeError):
            variable_set, bad = VariableSet.default(), True
        pose_files = []
        items = raw.get("pose_files", [])
        for x in items if isinstance(items, list) else []:
            try:
                entry = PoseFileEntry.from_dict(x)
                numbers_ok = all(v is None or (isinstance(v, (int, float)) and not isinstance(v, bool))
                                 for v in (entry.fps, entry.likelihood_cutoff))
                if not (numbers_ok and isinstance(entry.source, str)):
                    raise TypeError("pose file")
                pose_files.append(entry)
            except (KeyError, TypeError, ValueError, AttributeError, IndexError):
                bad = True
        bad = bad or not isinstance(items, list)
        relocations: list[tuple[str, str]] = []
        pairs = raw.get("relocations", [])
        for pair in pairs if isinstance(pairs, list) else []:
            if isinstance(pair, list) and len(pair) == 2 and all(isinstance(v, str) for v in pair):
                relocations.append((pair[0], pair[1]))
            else:
                bad = True
        bad = bad or not isinstance(pairs, list)
        state = KinematicsState(variable_set, tuple(pose_files), tuple(relocations))
        return state, problem if bad else None

    def set_kinematics_state(self, state: KinematicsState) -> None:
        """Store the Kinematics tab state and save the project file."""
        self._data["kinematics"] = state.to_dict()
        self._changed()

    def set_annotation_settings(self, settings: AnnotationSettings) -> None:
        """Store the settings and save the project file."""
        self._data["annotation_settings"] = settings.to_dict()
        self._changed()

    def _labels_dir(self, video_id: str) -> Path:
        return self.folder / "labels" / video_id

    def labels(self, video_id: str) -> dict[int, Pose]:
        """frame -> label; {} when nothing is saved."""
        from fintrack.core.labels import COLLECTED_DATA, frame_from_image_name, read_collected_data

        self._raw(video_id)
        file = self._labels_dir(video_id) / f"{COLLECTED_DATA}.h5"
        if not file.is_file():
            return {}
        return {frame_from_image_name(name): pose for name, pose in read_collected_data(file).items()}

    def save_labels(self, video_id: str, labels: Mapping[int, Pose], *, review_changed: bool = False) -> None:
        """Replaces the video's label set: an adjusted full-frame PNG per labeled frame (current recipe), then CollectedData.

        With review_changed=True, an approved frame whose pose changed (NaN-aware) gets the decision "relabel", saved
        in the project file: an edit must be reviewed again before it is trained on. The labeling window sets it.
        """
        import shutil
        from dataclasses import replace

        import cv2

        from fintrack.core.labels import COLLECTED_DATA, image_name, write_collected_data
        from fintrack.core.recipe import apply_recipe

        self._raw(video_id)
        folder = self._labels_dir(video_id)
        if not labels:
            shutil.rmtree(folder, ignore_errors=True)
            return
        frames = sorted(int(f) for f in labels)
        folder.mkdir(parents=True, exist_ok=True)
        poses = {image_name(f): labels[f] for f in frames}
        recipe = replace(self.recipe(video_id), crop=None)  # full frame: labels are in original pixels
        background = self.background(video_id) if recipe.motion_view else None
        with self.open_video(video_id) as video:
            for f in frames:
                image = apply_recipe(video.frame(f), recipe, background)
                ok, buf = cv2.imencode(".png", image)  # imencode + tofile: cv2.imwrite fails on non-ASCII paths
                if not ok:
                    raise OSError(f"Cannot encode label image for frame {f}")
                buf.tofile(str(self.label_image_path(video_id, f)))
        before = self.labels(video_id) if review_changed else {}
        write_collected_data(folder / f"{COLLECTED_DATA}.h5", poses)
        for png in folder.glob("img*.png"):
            if png.name not in poses:
                png.unlink()
        if review_changed:
            self.reset_changed_approvals(video_id, before, {f: labels[f] for f in frames})

    def reset_changed_approvals(self, video_id: str, before: Mapping[int, Pose], after: Mapping[int, Pose]) -> None:
        """Approved frames of `after` whose pose differs from `before` (NaN-aware; absent counts as different) get the
        decision "relabel"; the project file is saved when any changed. What save_labels(review_changed=True) does."""
        self._raw(video_id)
        review = self._data.get("review", {}).get(video_id, {})
        changed = False
        for frame, pose in after.items():
            key = str(int(frame))
            if review.get(key) != "approved":
                continue
            old = before.get(int(frame))
            if old is None or not np.array_equal(
                np.asarray(old.xy, float), np.asarray(pose.xy, float), equal_nan=True
            ):
                review[key] = "relabel"
                changed = True
        if changed:
            self._changed()

    def label_image_path(self, video_id: str, frame: int) -> Path:
        """<project>/labels/<video_id>/img000123.png (the file need not exist)."""
        from fintrack.core.labels import image_name

        return self._labels_dir(video_id) / image_name(frame)

    def review_decisions(self) -> dict[tuple[str, int], str]:
        """(video_id, frame) -> "approved" | "relabel" | "rejected"; unreviewed frames are absent."""
        return {
            (video_id, int(frame)): decision
            for video_id, frames in self._data.get("review", {}).items()
            for frame, decision in frames.items()
        }

    def set_review_decision(self, video_id: str, frame: int, decision: str | None) -> None:
        """Store (or, with None, clear) the review decision of one frame and save the project file."""
        if decision is not None and decision not in REVIEW_DECISIONS:
            raise ValueError(f"decision must be one of {REVIEW_DECISIONS} or None, got {decision!r}")
        self._raw(video_id)
        review = self._section("review")
        frames = review.setdefault(video_id, {})
        if decision is None:
            frames.pop(str(int(frame)), None)
            if not frames:
                del review[video_id]
        else:
            frames[str(int(frame))] = decision
        self._changed()

    def approved_labels(self) -> dict[str, dict[int, Pose]]:
        """Per video, the labels of frames that are labeled now and approved; videos without any are absent."""
        approved = {key for key, decision in self.review_decisions().items() if decision == "approved"}
        out: dict[str, dict[int, Pose]] = {}
        for entry in self.videos():
            if not any(v == entry.video_id for v, _ in approved):
                continue
            keep = {f: pose for f, pose in self.labels(entry.video_id).items() if (entry.video_id, f) in approved}
            if keep:
                out[entry.video_id] = keep
        return out

    def run_history(self) -> list[dict]:
        """Past annotation runs, oldest first."""
        return [dict(r) for r in self._data.get("runs", [])]

    def add_run(self, record: Mapping) -> None:
        """Append an annotation-run record and save the project file."""
        self._data.setdefault("runs", []).append(dict(record))
        self._changed()


def _replace_with_retry(source: str | os.PathLike, target: str | os.PathLike) -> None:
    """os.replace, retried on PermissionError (antivirus, a sync client or another reader may briefly hold the file)."""
    delay = _REPLACE_DELAY_S
    for attempt in range(_REPLACE_TRIES):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == _REPLACE_TRIES - 1:
                raise
            time.sleep(delay)
            delay *= 2


# -- project lock ------------------------------------------------------------------------------------------------
LOCKED_MESSAGE = "This project is open in another fintrack window."
_held_locks: dict[str, tuple[Path, int]] = {}  # normcased folder -> (lock file, open Project instances here)
_atexit_registered = False


def lock_file(folder: str | os.PathLike) -> Path:
    """The lock file of the project in `folder`: <user settings folder>/locks/<sha1 of the resolved, normcased folder,
    16 hex digits>.lock. It lives outside the project, so the project folder holds only the project's own files."""
    from fintrack.core.settings import settings_path  # lazy: settings imports the annotation types

    key = hashlib.sha1(os.path.normcase(str(Path(folder).resolve())).encode("utf-8")).hexdigest()[:16]
    return settings_path().parent / "locks" / f"{key}.lock"


def _lock_info(folder: Path) -> dict:
    return {
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project": str(Path(folder).resolve()),
    }


def _read_lock(file: Path) -> dict | None:
    try:
        info = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return info if isinstance(info, dict) else None


def _is_ours(info: dict) -> bool:
    return info.get("pid") == os.getpid() and info.get("host") == socket.gethostname()


def _check_not_held(file: Path, info: dict | None) -> None:
    """ProjectLockedError when `info` names another fintrack process that may still be running."""
    if info is None or _is_ours(info):
        return  # unreadable (a crash mid-write) or this process: take it
    from fintrack.core.finetune_data import _pid_alive

    pid, host = info.get("pid"), info.get("host")
    if host == socket.gethostname():
        if isinstance(pid, int) and not isinstance(pid, bool) and _pid_alive(pid):
            raise ProjectLockedError(f"{LOCKED_MESSAGE} (process {pid}, since {info.get('time', '?')})")
        return  # stale: that process is gone
    raise ProjectLockedError(  # another computer: its process cannot be checked from here
        f"{LOCKED_MESSAGE} (on computer {host}, since {info.get('time', '?')}). "
        f"If fintrack is not running there, delete {file} and open the project again."
    )


def _acquire_lock(folder: Path) -> str:
    """Take (or, in this process, share) the project's lock; ProjectLockedError if another live process holds it.
    Returns the key to release it with. A lock file that cannot be written does not stop the project opening."""
    global _atexit_registered
    file = lock_file(folder)
    key = os.path.normcase(str(Path(folder).resolve()))
    held = _held_locks.get(key)
    if held is not None:
        _held_locks[key] = (held[0], held[1] + 1)
        return key
    text = json.dumps(_lock_info(folder))
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(file, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError:
        _check_not_held(file, _read_lock(file))
        try:
            file.write_text(text, encoding="utf-8")  # take over a stale or unreadable lock
        except OSError:
            pass
    except OSError:
        pass  # e.g. a read-only folder: saving will report the problem
    else:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
    _held_locks[key] = (file, 1)
    if not _atexit_registered:
        atexit.register(_release_all_locks)
        _atexit_registered = True
    return key


def _release_lock(key: str) -> None:
    held = _held_locks.get(key)
    if held is None:
        return
    file, count = held
    if count > 1:
        _held_locks[key] = (file, count - 1)
        return
    del _held_locks[key]
    info = _read_lock(file)
    if info is not None and _is_ours(info):
        try:
            file.unlink()
        except OSError:
            pass  # left behind: the next open sees a dead pid and takes it over


def _release_all_locks() -> None:
    for key in list(_held_locks):
        _held_locks[key] = (_held_locks[key][0], 1)
        _release_lock(key)
