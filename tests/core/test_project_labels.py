"""Acceptance tests for label storage in the project (ticket #10; #1 user stories on labeling)."""

from __future__ import annotations

import cv2
import numpy as np
from synthetic import write_avi

from fintrack.core import (
    KEYPOINTS,
    PROJECT_FILE,
    AdjustmentRecipe,
    Pose,
    Project,
    read_collected_data,
)

ATOL = 1e-9  # float64 through h5 is exact; guards float formatting only
CROP = (10, 5, 40, 30)


def _project(tmp_path):
    project = Project.create(tmp_path / "proj")
    (video_id,) = project.add_videos([write_avi(tmp_path / "v.avi", n=20, size=(64, 48))])
    return project, video_id


def _pose(dx=0.0) -> Pose:
    xy = np.full((len(KEYPOINTS), 2), np.nan)
    xy[0], xy[1], xy[2] = (20 + dx, 12), (20 + dx, 8), (30 + dx, 10)
    for k in range(1, 10):
        xy[2 + k] = (30 + dx + 2 * k, 10)
    xy[5] = np.nan  # a partly labeled pose
    return Pose(xy=xy)


def _files(folder):
    return {
        p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file() and p.name != PROJECT_FILE
    }


def _same(a: Pose, b: Pose):
    np.testing.assert_allclose(a.xy, b.xy, atol=ATOL, equal_nan=True)


def _read_png(path):
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)


def test_labels_empty_initially(tmp_path):
    project, vid = _project(tmp_path)
    assert project.labels(vid) == {}


def test_save_and_reopen_labels(tmp_path):
    project, vid = _project(tmp_path)
    saved = {3: _pose(), 7: _pose(1.0)}
    project.save_labels(vid, saved)
    back = Project.open(project.folder).labels(vid)
    assert sorted(back) == [3, 7]
    for frame, pose in saved.items():
        _same(back[frame], pose)


def test_png_written_per_labeled_frame_only(tmp_path):
    project, vid = _project(tmp_path)
    before = _files(project.folder)
    project.save_labels(vid, {3: _pose(), 7: _pose()})
    base = f"labels/{vid}/"
    expected = {base + n for n in ("img000003.png", "img000007.png", "CollectedData_fintrack.h5",
                                   "CollectedData_fintrack.csv")}
    assert _files(project.folder) - before == expected


def test_png_is_adjusted_full_frame(tmp_path):
    project, vid = _project(tmp_path)
    project.set_recipe([vid], AdjustmentRecipe(invert=True, crop=CROP))
    project.save_labels(vid, {3: _pose()})
    assert _read_png(project.label_image_path(vid, 3)).shape[:2] == (48, 64)


def test_png_is_inverted(tmp_path):
    project, vid = _project(tmp_path)
    project.set_recipe([vid], AdjustmentRecipe(invert=True, crop=CROP))
    project.save_labels(vid, {3: _pose()})
    img = _read_png(project.label_image_path(vid, 3))
    assert int(img.reshape(-1, 1)[0, 0]) == 255 - 30  # frame 3 is grey 30


def test_png_matches_label_coordinates(tmp_path):
    project, vid = _project(tmp_path)
    project.set_recipe([vid], AdjustmentRecipe(invert=True, crop=CROP))
    xy = np.full((len(KEYPOINTS), 2), np.nan)
    xy[2] = (20, 10)
    project.save_labels(vid, {3: Pose(xy=xy)})
    stored = read_collected_data(project.folder / "labels" / vid / "CollectedData_fintrack.h5")["img000003.png"]
    np.testing.assert_allclose(stored.xy[2], (20, 10), atol=ATOL)
    assert _read_png(project.label_image_path(vid, 3)).shape[:2] == (48, 64)  # uncropped, so (20, 10) is valid


def test_label_image_path(tmp_path):
    project, vid = _project(tmp_path)
    assert project.label_image_path(vid, 123) == project.folder / "labels" / vid / "img000123.png"


def test_removing_a_frame_removes_its_png(tmp_path):
    project, vid = _project(tmp_path)
    project.save_labels(vid, {3: _pose(), 7: _pose()})
    project.save_labels(vid, {3: _pose()})
    assert not project.label_image_path(vid, 7).exists()
    assert project.label_image_path(vid, 3).exists()


def test_empty_labels_remove_folder(tmp_path):
    project, vid = _project(tmp_path)
    project.save_labels(vid, {3: _pose()})
    project.save_labels(vid, {})
    assert not (project.folder / "labels" / vid).exists()
