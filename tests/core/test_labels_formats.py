"""Inner-loop tests for label storage details the acceptance tests leave open (ticket #10)."""

from __future__ import annotations

import cv2
import numpy as np
from synthetic import write_avi

from fintrack.core import KEYPOINTS, Pose, Project, read_collected_data


def _pose() -> Pose:
    xy = np.arange(len(KEYPOINTS) * 2, dtype=float).reshape(-1, 2)
    xy[1] = np.nan
    return Pose(xy=xy)


def test_reads_csv_with_single_string_index(tmp_path):
    lines = ["scorer," + ",".join(["s"] * 4), "bodyparts," + ",".join(f"{k},{k}" for k in KEYPOINTS[:2]),
             "coords,x,y,x,y", "labeled-data/f/img000004.png,1.5,2.5,,"]
    path = tmp_path / "c.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pose = read_collected_data(path)["img000004.png"]
    np.testing.assert_allclose(pose.xy[0], (1.5, 2.5))
    assert np.isnan(pose.xy[1:]).all()


def test_label_png_written_under_non_ascii_project_path(tmp_path):
    project = Project.create(tmp_path / "pröjekt")
    (vid,) = project.add_videos([write_avi(tmp_path / "v.avi", n=5, size=(64, 48))])
    project.save_labels(vid, {2: _pose()})
    image = cv2.imdecode(np.fromfile(project.label_image_path(vid, 2), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert image.shape[:2] == (48, 64)
