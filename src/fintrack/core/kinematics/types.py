"""Shared kinematics types (spec #16): definitions, checks, evaluations, pose-file entries and the project state."""

from __future__ import annotations

import enum
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fintrack.core.errors import FintrackError


class KinematicsError(FintrackError):
    """Base class of every kinematics error."""


class PoseFileError(KinematicsError):
    """A pose file is unreadable, in the wrong format or lacks a keypoint."""


class ValueType(enum.Enum):
    """The type of a checked definition."""

    POINT = "point"
    VECTOR = "vector"
    NUMBER = "number"
    ANGLE = "angle"
    SUMMARY = "summary"


REFERENCE_FRAME_NAMES = ("origin", "v_ref", "v_inv")
REFERENCE_FRAME_LABELS = ("Origin", "Reference vector", "Inverse reference vector")  # default Names
KEYPOINT_NAMES = ("p_eyeL", "p_eyeR", "p_sb") + tuple(f"p_t{i}" for i in range(1, 10))


@dataclass(frozen=True)
class Definition:
    """One row of the variable table: the formula ``text`` plus a free-text Name (``label``) and ``note``."""

    text: str
    pinned: bool = False
    label: str = ""
    note: str = ""

    def to_dict(self) -> dict:
        d = {"text": self.text, "pinned": self.pinned}
        if self.label:  # written only when set, so files without names stay as before
            d["label"] = self.label
        if self.note:
            d["note"] = self.note
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Definition:
        label, note = d.get("label"), d.get("note")
        return cls(
            text=d["text"],
            pinned=d.get("pinned") is True,  # only JSON true pins a row
            label=label if isinstance(label, str) else "",
            note=note if isinstance(note, str) else "",
        )


@dataclass(frozen=True)
class VariableSet:
    """The ordered definitions, reference-frame rows first."""

    definitions: tuple[Definition, ...]

    @classmethod
    def default(cls) -> VariableSet:
        return cls(
            tuple(
                Definition(text, pinned=True, label=label)
                for text, label in zip(
                    ("origin = p_sb", "v_ref = mid(p_eyeL, p_eyeR) - p_sb", "v_inv = -v_ref"), REFERENCE_FRAME_LABELS
                )
            )
        )

    def to_dict(self) -> dict:
        return {"schema_version": 1, "definitions": [d.to_dict() for d in self.definitions]}

    @classmethod
    def from_dict(cls, d: dict) -> VariableSet:
        return cls(tuple(Definition.from_dict(x) for x in d["definitions"]))


@dataclass(frozen=True)
class RowCheck:
    """Result of checking one Definition."""

    name: str | None
    ok: bool
    message: str
    span: tuple[int, int] | None
    value_type: ValueType | None
    unit: str
    members: tuple[int, ...]


@dataclass(frozen=True)
class GeometryItem:
    """Something the sketch draws for one variable or family member."""

    kind: str
    xy: np.ndarray
    label: str = ""


@dataclass
class Evaluation:
    """Result of evaluating a VariableSet on one pose track."""

    checks: list[RowCheck]
    traces: dict[str, np.ndarray]
    summaries: dict[str, float]
    value_types: dict[str, ValueType]
    units: dict[str, str]
    geometry: dict[str, tuple[GeometryItem, ...]]
    frames: np.ndarray
    frames_with_missing_keypoints: int = 0  # frames where any keypoint's xy is missing (NaN)


@dataclass(frozen=True)
class PoseFileEntry:
    """One row of the Kinematics tab's pose-file list."""

    path: Path
    source: str
    video_id: str | None = None
    run_date: str | None = None
    fps: float | None = None
    ticked: bool = False
    window: tuple[int, int] | None = None
    likelihood_cutoff: float | None = None

    def to_dict(self) -> dict:
        return {
            "path": str(self.path),
            "source": self.source,
            "video_id": self.video_id,
            "run_date": self.run_date,
            "fps": self.fps,
            "ticked": self.ticked,
            "window": None if self.window is None else [int(self.window[0]), int(self.window[1])],
            "likelihood_cutoff": self.likelihood_cutoff,
        }

    @classmethod
    def from_dict(cls, d: dict) -> PoseFileEntry:
        window = d.get("window")
        return cls(
            path=Path(d["path"]),
            source=d["source"],
            video_id=d.get("video_id"),
            run_date=d.get("run_date"),
            fps=d.get("fps"),
            ticked=d.get("ticked") is True,
            window=None if window is None else (int(window[0]), int(window[1])),
            likelihood_cutoff=d.get("likelihood_cutoff"),
        )


@dataclass(frozen=True)
class KinematicsState:
    """What the project stores for the Kinematics tab. ``relocations`` maps a run output's recorded path to where
    the user pointed fintrack after it moved (run rows are rebuilt from the run history on load)."""

    variable_set: VariableSet
    pose_files: tuple[PoseFileEntry, ...] = ()
    relocations: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict:
        d = {"variable_set": self.variable_set.to_dict(), "pose_files": [e.to_dict() for e in self.pose_files]}
        if self.relocations:
            d["relocations"] = [[old, new] for old, new in self.relocations]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> KinematicsState:
        return cls(
            VariableSet.from_dict(d["variable_set"]),
            tuple(PoseFileEntry.from_dict(x) for x in d.get("pose_files", [])),
            tuple((str(old), str(new)) for old, new in d.get("relocations", [])),
        )


@dataclass(frozen=True)
class LibraryEntry:
    """A named set of definitions the user can add from the library. ``title`` is the entry's Name and
    ``description`` its Note; its own row (the last definition) carries both as its label and note."""

    title: str
    definitions: tuple[Definition, ...]
    description: str
