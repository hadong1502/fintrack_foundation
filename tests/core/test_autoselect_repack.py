"""Auto-select always fills the requested count when it fits (flaky-test diagnosis, ticket #9)."""

from __future__ import annotations

import numpy as np
import pytest

from fintrack.core import AdjustmentRecipe, auto_select


class _Video:
    n_frames = 240

    def frame(self, i):
        return np.full((48, 64), (i * 7) % 256 if i % 40 < 20 else 30, np.uint8)


@pytest.mark.parametrize("seed", range(50))
def test_twenty_frames_fit_ten_apart_for_every_seed(seed):
    out = auto_select({"v": _Video()}, {"v": AdjustmentRecipe()}, 20, min_spacing=10, seed=seed)["v"]
    assert len(out) == 20
    assert out == sorted(out) and all(b - a >= 10 for a, b in zip(out, out[1:]))
