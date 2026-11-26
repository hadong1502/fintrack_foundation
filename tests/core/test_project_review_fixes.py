"""Spec-review fixes (#1) in Project: I3 (a removed video's labels never pass to a new video with the same id) and M5
(a briefly locked project file does not fail the save)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from synthetic import write_avi

from fintrack.core import KEYPOINTS, Pose, Project, ProjectError
from fintrack.core import project as project_module
from fintrack.core.project import PROJECT_FILE


def _pose(value: float) -> Pose:
    return Pose(xy=np.full((len(KEYPOINTS), 2), value))


# -- I3 ----------------------------------------------------------------------------------------------------------
def _two_fish(tmp_path):
    a = write_avi(tmp_path / "A" / "fish.avi", n=20)
    b = write_avi(tmp_path / "B" / "fish.avi", n=20)
    return a, b


def test_a_new_video_with_a_removed_videos_id_starts_without_labels(tmp_path):
    """The reviewer's scenario: add A/fish.avi, label + approve frame 3, remove it, add B/fish.avi (id "fish")."""
    a, b = _two_fish(tmp_path)
    project = Project.create(tmp_path / "proj")
    (old,) = project.add_videos([a])
    project.save_labels(old, {3: _pose(1.0)})
    project.set_review_decision(old, 3, "approved")
    project.add_frames(old, [3, 9])
    project.remove_video(old)
    (new,) = project.add_videos([b])
    assert new == old  # the id is reused ...
    assert project.labels(new) == {}  # ... but none of the old video's data is
    assert project.review_decisions() == {}
    assert project.frame_selection(new) == []
    assert project.approved_labels() == {}


def test_removed_labels_are_kept_on_disk_under_a_removed_name(tmp_path):
    a, _b = _two_fish(tmp_path)
    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([a])
    project.save_labels(vid, {3: _pose(1.0)})
    project.remove_video(vid)
    labels_root = project.folder / "labels"
    assert not (labels_root / vid).exists()
    (kept,) = [p for p in labels_root.iterdir() if p.is_dir()]
    assert kept.name.startswith(f"_removed-{vid}-")
    stamp = kept.name[len(f"_removed-{vid}-"):]
    assert len(stamp) == len("YYYYmmdd-HHMMSS") and stamp[8] == "-" and (stamp[:8] + stamp[9:]).isdigit()
    assert (kept / "img000003.png").is_file()


def test_removing_a_video_without_labels_creates_nothing(tmp_path):
    a, _b = _two_fish(tmp_path)
    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([a])
    project.remove_video(vid)
    assert not (project.folder / "labels").exists()


def test_removed_labels_do_not_pass_to_a_reopened_project(tmp_path):
    a, b = _two_fish(tmp_path)
    project = Project.create(tmp_path / "proj")
    (old,) = project.add_videos([a])
    project.save_labels(old, {3: _pose(1.0)})
    project.remove_video(old)
    (new,) = project.add_videos([b])
    assert Project.open(project.folder).labels(new) == {}


# -- M5 ----------------------------------------------------------------------------------------------------------
def _flaky_replace(monkeypatch, times: int | None):
    """os.replace onto the project file raises PermissionError `times` times (always when None)."""
    real, count = os.replace, {"n": 0}

    def flaky(src, dst, *args, **kwargs):
        if Path(dst).name == PROJECT_FILE and (times is None or count["n"] < times):
            count["n"] += 1
            raise PermissionError(5, "Access is denied")
        return real(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", flaky)
    monkeypatch.setattr(project_module, "_REPLACE_DELAY_S", 0.0, raising=False)
    return count


def test_save_retries_a_briefly_locked_project_file(tmp_path, monkeypatch):
    project = Project.create(tmp_path / "proj")
    count = _flaky_replace(monkeypatch, 2)
    project.name = "renamed"
    project.save()
    assert count["n"] == 2
    assert Project.open(project.folder).name == "renamed"
    assert not list(project.folder.glob(f"{PROJECT_FILE}.*.tmp"))


def test_save_gives_up_with_a_project_error_and_leaves_no_temp_file(tmp_path, monkeypatch):
    project = Project.create(tmp_path / "proj")
    count = _flaky_replace(monkeypatch, None)
    with pytest.raises(ProjectError):
        project.save()
    assert count["n"] == 6  # the same number of tries as the model library's install
    assert not list(project.folder.glob(f"{PROJECT_FILE}.*.tmp"))


# -- I2 (controller ruling: opt-in review_changed) -----------------------------------------------------------------
def _labeled(tmp_path):
    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([write_avi(tmp_path / "fish.avi", n=20)])
    project.save_labels(vid, {3: _pose(5.0), 7: _pose(6.0)})
    project.set_review_decision(vid, 3, "approved")
    project.set_review_decision(vid, 7, "approved")
    return project, vid


def _pose_missing(value: float, k: int) -> Pose:
    xy = np.full((len(KEYPOINTS), 2), value)
    xy[k] = np.nan
    return Pose(xy=xy)


def test_review_changed_turns_a_changed_approved_frame_into_relabel(tmp_path):
    project, vid = _labeled(tmp_path)
    project.save_labels(vid, {3: _pose(9.0), 7: _pose(6.0)}, review_changed=True)
    assert project.review_decisions() == {(vid, 3): "relabel", (vid, 7): "approved"}
    assert Project.open(project.folder).review_decisions() == {(vid, 3): "relabel", (vid, 7): "approved"}
    assert sorted(project.approved_labels()[vid]) == [7]


def test_review_changed_compares_missing_points_nan_aware(tmp_path):
    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([write_avi(tmp_path / "fish.avi", n=20)])
    project.save_labels(vid, {3: _pose_missing(5.0, 4), 7: _pose(6.0)})
    project.set_review_decision(vid, 3, "approved")
    project.set_review_decision(vid, 7, "approved")
    project.save_labels(vid, {3: _pose_missing(5.0, 4), 7: _pose_missing(6.0, 2)}, review_changed=True)
    assert project.review_decisions() == {(vid, 3): "approved", (vid, 7): "relabel"}


def test_review_changed_leaves_rejected_and_unreviewed_frames_alone(tmp_path):
    project, vid = _labeled(tmp_path)
    project.set_review_decision(vid, 7, "rejected")
    project.save_labels(vid, {3: _pose(5.0), 7: _pose(1.0), 9: _pose(2.0)}, review_changed=True)
    assert project.review_decisions() == {(vid, 3): "approved", (vid, 7): "rejected"}


def test_without_review_changed_an_edited_approved_frame_stays_approved(tmp_path):
    """The default keeps ticket #11's contract (test_approved_labels_reflects_edited_poses)."""
    project, vid = _labeled(tmp_path)
    project.save_labels(vid, {3: _pose(9.0), 7: _pose(6.0)})
    assert project.review_decisions() == {(vid, 3): "approved", (vid, 7): "approved"}
