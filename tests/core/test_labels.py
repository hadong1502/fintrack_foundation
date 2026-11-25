"""Acceptance tests for CollectedData I/O and label QC checks (ticket #10; #1 user stories on labeling)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fintrack.core import (
    KEYPOINTS,
    Pose,
    check_labels,
    eye_sides_swapped,
    frame_from_image_name,
    image_name,
    read_collected_data,
    write_collected_data,
)

FRAME_SIZE = (200, 100)  # (width, height)
# Float64 values go through h5 (exact) and csv (repr round trip, exact); the tolerance only guards float formatting.
ATOL = 1e-9


def _pose(eye_left=(40, 52), eye_right=(40, 48), swimbladder=(50, 50), tail_step=6.0) -> Pose:
    """Head pointing left: eyes at x=40, swim bladder (50, 50), tail k at (50 + step*k, 50)."""
    xy = np.full((len(KEYPOINTS), 2), np.nan)
    xy[0], xy[1], xy[2] = eye_left, eye_right, swimbladder
    for k in range(1, 10):
        xy[2 + k] = (50 + tail_step * k, 50)
    return Pose(xy=xy)


def _assert_same(a: Pose, b: Pose):
    np.testing.assert_allclose(a.xy, b.xy, atol=ATOL, equal_nan=True)


def _flags(pose: Pose):
    return check_labels({"a": pose}, FRAME_SIZE)["a"]


def _codes(pose: Pose) -> list[str]:
    return [f.code for f in _flags(pose)]


def _two_poses():
    return {"img000001.png": _pose(), "img000002.png": Pose(xy=_pose().xy + 1.0)}


def _h5(tmp_path):
    h5 = tmp_path / "labeled" / "CollectedData_fintrack.h5"
    h5.parent.mkdir()
    return h5


# --- CollectedData I/O ------------------------------------------------------------------------------------------


def test_roundtrip_h5_and_csv(tmp_path):
    h5 = _h5(tmp_path)
    poses = _two_poses()
    write_collected_data(h5, poses)
    assert h5.exists() and h5.with_suffix(".csv").exists()
    for file in (h5, h5.with_suffix(".csv")):
        back = read_collected_data(file)
        assert list(back) == list(poses)
        for name, pose in poses.items():
            _assert_same(back[name], pose)
            assert back[name].likelihood is None


def test_roundtrip_with_invisible_points(tmp_path):
    h5 = _h5(tmp_path)
    xy = _pose().xy.copy()
    xy[1] = np.nan  # eye_right not visible
    write_collected_data(h5, {"img000001.png": Pose(xy=xy)})
    back = read_collected_data(h5)["img000001.png"]
    assert np.isnan(back.xy[1]).all() and not np.isnan(back.xy[0]).any()


def test_invisible_point_is_empty_csv_cell(tmp_path):
    h5 = _h5(tmp_path)
    xy = _pose().xy.copy()
    xy[1] = np.nan
    write_collected_data(h5, {"img000001.png": Pose(xy=xy)})
    row = h5.with_suffix(".csv").read_text().strip().splitlines()[-1].split(",")
    # 3 index columns (labeled-data, folder, image), then x, y per keypoint: eye_right x, y are fields 5 and 6.
    assert row[5:7] == ["", ""]


def test_invisible_point_reads_nan_from_csv(tmp_path):
    h5 = _h5(tmp_path)
    xy = _pose().xy.copy()
    xy[1] = np.nan
    write_collected_data(h5, {"img000001.png": Pose(xy=xy)})
    back = read_collected_data(h5.with_suffix(".csv"))["img000001.png"]
    assert np.isnan(back.xy[1]).all()


def test_layout_matches_deeplabcut(tmp_path):
    h5 = _h5(tmp_path)
    write_collected_data(h5, _two_poses())
    df = pd.read_hdf(h5, "df_with_missing")
    assert list(df.columns.names) == ["scorer", "bodyparts", "coords"]
    assert list(df.columns.get_level_values("coords").unique()) == ["x", "y"]
    assert df.index.nlevels == 3
    assert set(df.index.get_level_values(0)) == {"labeled-data"}
    assert set(df.index.get_level_values(1)) == {"labeled"}


def test_reads_replay_collected_data(base_package_dir):
    files = sorted((base_package_dir / "replay").rglob("CollectedData_fintrack.h5"))
    if not files:
        pytest.skip("base package has no replay CollectedData")
    poses = read_collected_data(files[0])
    assert len(poses) >= 1 and all(p.xy.shape == (12, 2) for p in poses.values())


# --- eye convention ---------------------------------------------------------------------------------------------


def test_eye_convention_head_left():
    assert eye_sides_swapped(_pose()) is False


def test_eye_convention_head_left_exchanged_is_swapped():
    assert eye_sides_swapped(_pose(eye_left=(40, 48), eye_right=(40, 52))) is True


def test_eye_convention_head_up():
    # eyes above the swim bladder (image y down); eye_left is the image-left eye
    assert eye_sides_swapped(_pose(eye_left=(46, 40), eye_right=(54, 40))) is False


def test_eye_convention_head_up_exchanged_is_swapped():
    assert eye_sides_swapped(_pose(eye_left=(54, 40), eye_right=(46, 40))) is True


def test_eye_check_needs_three_points():
    assert eye_sides_swapped(_pose(swimbladder=(np.nan, np.nan))) is None


# --- QC checks --------------------------------------------------------------------------------------------------


def test_check_labels_clean_pose_has_no_flags():
    assert check_labels({"a": _pose()}, FRAME_SIZE) == {"a": []}


def _tail5_on_tail4() -> Pose:
    pose = _pose()
    pose.xy[2 + 5] = (74, 50)  # onto tail4: segments 0 and 12 against a median of 6
    return pose


def _tail9_outside() -> Pose:
    pose = _pose()
    pose.xy[2 + 9] = (250, 50)
    return pose


@pytest.mark.parametrize(
    "pose, code, keypoint",
    [
        (_pose(eye_left=(40, 48), eye_right=(40, 52)), "eyes_swapped", None),
        (_tail9_outside(), "outside_frame", "tail9"),
        (_tail5_on_tail4(), "uneven_tail_spacing", None),
        (_pose(tail_step=1.0), "tail_length_outlier", None),
    ],
    ids=["swapped_eyes", "tail9_outside", "tail5_on_tail4", "tail_too_short"],
)
def test_check_labels_flags(pose, code, keypoint):
    # The expected code is among the flags (other flags may legitimately accompany it).
    matching = [f for f in _flags(pose) if f.code == code]
    assert matching, f"{code} not in {_codes(pose)}"
    if keypoint is not None:
        assert any(f.keypoint == keypoint for f in matching)


def test_check_labels_flags_have_plain_messages():
    flags = _flags(_tail9_outside())
    assert flags and all(isinstance(f.message, str) and f.message for f in flags)


def test_qc_skips_missing_points_tail():
    xy = _pose().xy.copy()
    xy[3:] = np.nan
    assert _codes(Pose(xy=xy)) == []


def test_qc_skips_missing_points_eyes():
    xy = _pose().xy.copy()
    xy[0:2] = np.nan
    assert "eyes_swapped" not in _codes(Pose(xy=xy))


def test_qc_result_has_every_key():
    assert set(check_labels({"a": _pose(), "b": Pose.empty()}, FRAME_SIZE)) == {"a", "b"}


def test_image_name_roundtrip():
    assert image_name(123) == "img000123.png"
    assert frame_from_image_name("img000123.png") == 123
