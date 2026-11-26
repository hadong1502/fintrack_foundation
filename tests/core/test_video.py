"""Acceptance tests for the video source (#3): frame access for avi/mp4/mov and tif stacks."""

from __future__ import annotations

import numpy as np
import pytest
from synthetic import write_avi, write_mp4, write_tif

from fintrack.core import VideoError, open_video

# Tolerances: FFV1 is lossless but the grey -> YUV -> grey round trip can shift a level by 1 (abs=1);
# colour -> gray conversion adds up to 2; mp4v/mov are lossy (abs=4).


@pytest.fixture
def avi(tmp_path):
    return write_avi(tmp_path / "v.avi")


@pytest.fixture
def tif(tmp_path):
    return write_tif(tmp_path / "s.tif")


def test_avi_reports_frame_count_fps_and_size(avi):
    with open_video(avi) as v:
        assert (v.n_frames, v.fps, (v.width, v.height)) == (20, pytest.approx(30.0), (64, 48))


def test_avi_frame_is_gray_uint8(avi):
    with open_video(avi) as v:
        f = v.frame(3)
        assert f.dtype == np.uint8 and f.shape == (48, 64)


@pytest.mark.parametrize("i", [0, 7, 19])
def test_avi_frame_values(avi, i):
    with open_video(avi) as v:
        assert v.frame(i).mean() == pytest.approx(10 * i, abs=1)


def test_color_avi_converted_to_gray(tmp_path):
    path = write_avi(tmp_path / "c.avi", color=True)
    with open_video(path) as v:
        f = v.frame(5)
        assert f.ndim == 2 and f.mean() == pytest.approx(50, abs=2)


def test_random_access_matches_sequential(avi):
    with open_video(avi) as v:
        for i in range(20):
            v.frame(i)
        means = [v.frame(i).mean() for i in (15, 2, 18, 3)]
    assert means == pytest.approx([150, 20, 180, 30], abs=1)


def test_random_access_matches_sequential_without_cache(avi):
    # cache_size=0 forces real decoder seeks instead of cache hits
    with open_video(avi, cache_size=0) as v:
        for i in range(20):
            v.frame(i)
        means = [v.frame(i).mean() for i in (15, 2, 18, 3)]
    assert means == pytest.approx([150, 20, 180, 30], abs=1)


@pytest.mark.parametrize("ext", [".mp4", ".mov"])
def test_mp4_and_mov_open(tmp_path, ext):
    path = write_mp4(tmp_path / f"m{ext}")
    with open_video(path) as v:
        assert v.n_frames == 20
        assert v.frame(10).mean() == pytest.approx(100, abs=4)


def test_tif_stack_reports_count_and_size(tif):
    with open_video(tif) as v:
        assert (v.n_frames, (v.width, v.height), v.fps) == (20, (64, 48), 0.0)


def test_tif_frame_values(tif):
    with open_video(tif) as v:
        assert np.all(v.frame(7) == 70)


def test_rgb_tif_converted_to_gray(tmp_path):
    path = write_tif(tmp_path / "rgb.tif", rgb=True)
    with open_video(path) as v:
        f = v.frame(4)
        assert f.shape == (48, 64) and np.all(f == 40)


def test_uint16_tif_is_scaled_to_full_8bit_range(tmp_path):
    path = write_tif(tmp_path / "u16.tif", dtype="uint16")
    with open_video(path) as v:
        # 10000/19000*255 = 134.2; lo/hi sampled from 10 evenly spread pages of 20 include pages 0 and 19.
        assert v.frame(0).max() == 0
        assert v.frame(19).min() == 255
        assert v.frame(10).mean() == pytest.approx(134, abs=1)


@pytest.mark.parametrize("index", [-1, 20])
def test_index_out_of_range_raises_index_error(avi, index):
    with open_video(avi) as v, pytest.raises(IndexError):
        v.frame(index)


def test_unsupported_extension_raises_video_error(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("not a video")
    with pytest.raises(VideoError):
        open_video(path)


def test_missing_file_raises_video_error_with_path(tmp_path):
    path = tmp_path / "gone.avi"
    with pytest.raises(VideoError) as excinfo:
        open_video(path)
    assert str(path) in str(excinfo.value)


def test_cache_never_exceeds_cache_size(avi):
    with open_video(avi, cache_size=4) as v:
        for i in range(20):
            v.frame(i)
        assert v.cached_frames == 4


def test_cache_size_zero_keeps_nothing(avi):
    with open_video(avi, cache_size=0) as v:
        for i in range(5):
            v.frame(i)
        assert v.cached_frames == 0


def test_returned_frame_is_read_only(avi):
    with open_video(avi) as v, pytest.raises(ValueError):
        v.frame(1)[0, 0] = 5


def test_frame_after_close_raises_video_error(avi):
    v = open_video(avi)
    v.close()
    with pytest.raises(VideoError):
        v.frame(0)


def test_opens_path_with_spaces_and_non_ascii(tmp_path):
    path = write_avi(tmp_path / "my fish ü" / "v ü.avi")
    with open_video(path) as v:
        assert v.n_frames == 20


def test_uppercase_extension_accepted(tmp_path):
    path = write_avi(tmp_path / "V.AVI")
    with open_video(path) as v:
        assert v.n_frames == 20
