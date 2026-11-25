"""Project: a folder holding videos (paths), recipes, frame selections, labels, review decisions and run history."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from fintrack.core.recipe import AdjustmentRecipe
    from fintrack.core.types import Pose
    from fintrack.core.video import VideoSource

PROJECT_SCHEMA_VERSION: int = 1
PROJECT_FILE = "fintrack_project.json"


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

    @classmethod
    def create(cls, folder: str | os.PathLike, name: str | None = None) -> Project:
        """ProjectError if the folder already holds a non-empty project."""
        raise NotImplementedError("implemented by ticket #3")

    @classmethod
    def open(cls, folder: str | os.PathLike) -> Project:
        """ProjectError if the folder is not a project or has a newer schema."""
        raise NotImplementedError("implemented by ticket #3")

    def save(self) -> None:
        raise NotImplementedError("implemented by ticket #3")

    def videos(self) -> list[VideoEntry]:
        raise NotImplementedError("implemented by ticket #3")

    def add_videos(self, paths: Iterable[str | os.PathLike]) -> list[str]:
        """Returns the video_ids; skips duplicates."""
        raise NotImplementedError("implemented by ticket #3")

    def remove_video(self, video_id: str) -> None:
        raise NotImplementedError("implemented by ticket #3")

    def relink_video(self, video_id: str, new_path: str | os.PathLike) -> None:
        raise NotImplementedError("implemented by ticket #3")

    def open_video(self, video_id: str) -> VideoSource:
        raise NotImplementedError("implemented by ticket #3")

    def video(self, video_id: str) -> VideoEntry:
        raise NotImplementedError("implemented by ticket #3")

    def _section(self, name: str) -> dict:
        raise NotImplementedError("implemented by ticket #3")

    def _changed(self) -> None:
        raise NotImplementedError("implemented by ticket #3")

    def recipe(self, video_id: str) -> AdjustmentRecipe:
        """The video's recipe; identity if unset."""
        raise NotImplementedError("implemented by ticket #4")

    def set_recipe(self, video_ids: Iterable[str], recipe: AdjustmentRecipe) -> None:
        raise NotImplementedError("implemented by ticket #4")

    def background(self, video_id: str) -> np.ndarray:
        """The motion-view background, computed once and cached in the project."""
        raise NotImplementedError("implemented by ticket #4")

    def frame_selection(self, video_id: str) -> list[int]:
        """Chosen frames, sorted and unique."""
        raise NotImplementedError("implemented by ticket #9")

    def set_frame_selection(self, video_id: str, frames: Iterable[int]) -> None:
        raise NotImplementedError("implemented by ticket #9")

    def labels(self, video_id: str) -> dict[int, Pose]:
        """frame -> label."""
        raise NotImplementedError("implemented by ticket #10")

    def save_labels(self, video_id: str, labels: Mapping[int, Pose]) -> None:
        """Writes CollectedData and the adjusted PNGs."""
        raise NotImplementedError("implemented by ticket #10")

    def review_decisions(self) -> dict[tuple[str, int], str]:
        """(video_id, frame) -> "approved" | "relabel" | "rejected"."""
        raise NotImplementedError("implemented by ticket #11")

    def set_review_decision(self, video_id: str, frame: int, decision: str) -> None:
        raise NotImplementedError("implemented by ticket #11")

    def run_history(self) -> list[dict]:
        raise NotImplementedError("implemented by ticket #12")

    def add_run(self, record: Mapping) -> None:
        raise NotImplementedError("implemented by ticket #12")
