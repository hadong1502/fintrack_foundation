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


def test_failed_h5_write_keeps_previous_files_and_leaves_no_temp(tmp_path, monkeypatch):
    import pandas as pd
    import pytest

    from fintrack.core import write_collected_data

    h5 = tmp_path / "f" / "CollectedData_fintrack.h5"
    write_collected_data(h5, {"img000001.png": _pose()})
    before = (h5.read_bytes(), h5.with_suffix(".csv").read_bytes())

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_hdf", boom)
    with pytest.raises(OSError):
        write_collected_data(h5, {"img000002.png": _pose()})
    assert (h5.read_bytes(), h5.with_suffix(".csv").read_bytes()) == before
    assert sorted(p.name for p in h5.parent.iterdir()) == ["CollectedData_fintrack.csv", "CollectedData_fintrack.h5"]


def test_write_without_images_is_a_clear_error(tmp_path):
    import pytest

    from fintrack.core import write_collected_data

    with pytest.raises(ValueError, match="without any image"):
        write_collected_data(tmp_path / "f" / "CollectedData_fintrack.h5", {})


def test_read_h5_without_keys_is_empty(tmp_path):
    import pandas as pd

    path = tmp_path / "e.h5"
    with pd.HDFStore(path, mode="w"):
        pass
    assert read_collected_data(path) == {}


def test_every_save_rewrites_pngs_with_the_current_recipe(tmp_path):
    from fintrack.core import AdjustmentRecipe

    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([write_avi(tmp_path / "v.avi", n=5, size=(64, 48))])
    project.save_labels(vid, {2: _pose()})
    read = lambda: cv2.imdecode(np.fromfile(project.label_image_path(vid, 2), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    before = read().astype(int)
    project.set_recipe([vid], AdjustmentRecipe(invert=True))
    project.save_labels(vid, {2: _pose()})
    np.testing.assert_array_equal(read().astype(int), 255 - before)
