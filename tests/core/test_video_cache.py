"""Inner-loop tests for the video source frame cache and tif edge cases."""

from __future__ import annotations

import pytest
from synthetic import write_avi, write_tif

from fintrack.core import open_video


def test_cache_evicts_least_recently_used(tmp_path):
    with open_video(write_avi(tmp_path / "v.avi"), cache_size=2) as v:
        f0 = v.frame(0)
        v.frame(1)
        v.frame(0)  # 0 is now the most recent
        v.frame(2)  # evicts 1, keeps 0
        assert v.frame(0) is f0


def test_close_is_idempotent_and_empties_cache(tmp_path):
    v = open_video(write_avi(tmp_path / "v.avi"))
    v.frame(0)
    v.close()
    v.close()
    assert v.cached_frames == 0


def test_tif_frames_are_read_only_and_contiguous(tmp_path):
    with open_video(write_tif(tmp_path / "s.tif", dtype="uint16")) as v:
        f = v.frame(3)
        assert f.flags.c_contiguous and not f.flags.writeable


def test_negative_cache_size_rejected(tmp_path):
    with pytest.raises(ValueError):
        open_video(write_avi(tmp_path / "v.avi"), cache_size=-1)
