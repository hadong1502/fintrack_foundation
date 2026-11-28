"""Regression tests for the #16 final-review fix pass, item 10: the sketch evaluates on the GUI thread, so one cursor
move in real-pose mode with every library entry on a 20,000-frame file must stay well under 100 ms, and the cached,
pruned evaluation must draw exactly what a fresh evaluation of the whole set gives at that frame.

Expected geometry and values come from evaluate() on the whole set (the reference); tolerance np.allclose defaults
(same float64 operations). Speed bound: median of 8 cursor moves (inside and across geometry blocks) under 100 ms,
the spec review's budget for work on the GUI thread; measured about 10-25 ms."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from kinematics_eval_helpers import KEYPOINT_NAMES

from fintrack.core import PoseTrack
from fintrack.core.annotate_outputs import pose_table
from fintrack.core.kinematics import Definition, PoseFileEntry, VariableSet, evaluate, library
from fintrack.ui.kinematics import FishSketch
from fintrack.ui.kinematics import sketch as sketch_module

FPS = 800.0


def _library_set() -> VariableSet:
    defs, names = list(VariableSet.default().definitions), set()
    for entry in library():
        for d in entry.definitions:
            name = d.text.split("=")[0].split("[")[0].strip()
            if name not in names:
                names.add(name)
                defs.append(Definition(d.text))
    return VariableSet(tuple(defs))


def _swimming_track(T: int) -> PoseTrack:
    """A straight fish whose tail sways sideways over time, with p_t5 missing every 97th frame."""
    rng = np.random.default_rng(0)
    base = np.array([[190, 100], [210, 100], [200, 120]] + [[200.0, 120 + 14 * k] for k in range(1, 10)], float)
    t = np.arange(T)
    sway = 10 * np.sin(t / 50.0)[:, None] * np.linspace(0, 1, 12)[None, :]
    xy = np.repeat(base[None], T, axis=0) + rng.normal(0, 0.5, (T, 12, 2))
    xy[:, :, 0] += sway
    xy[::97, KEYPOINT_NAMES.index("p_t5")] = np.nan
    return PoseTrack(frames=t, xy=xy, likelihood=np.full((T, 12), 0.9))


def _sketch(qtbot, tmp_path: Path, T: int, selected: str):
    track = _swimming_track(T)
    path = tmp_path / "long.h5"
    pose_table(track, "s").to_hdf(path, key="df_with_missing", format="table", mode="w")
    sketch = FishSketch()
    qtbot.addWidget(sketch)
    sketch.resize(400, 400)
    sketch.set_variable_set(_library_set())
    sketch.set_entries([PoseFileEntry(path=path, source="external", fps=FPS, ticked=True)])
    sketch.pose_box.setCurrentIndex(1)
    sketch.set_selected(selected)
    return sketch, track


def test_cursor_move_with_the_whole_library_on_20000_frames_is_under_100_ms(qtbot, tmp_path):
    sketch, _ = _sketch(qtbot, tmp_path, 20000, "dtheta")
    sketch.set_cursor_frame(0)
    sketch.drawn_items()  # the first view also reads the file
    times = []
    for frame in (100, 5000, 5001, 5002, 12000, 19999, 7000, 7001):
        t0 = time.perf_counter()
        sketch.set_cursor_frame(frame)
        sketch.drawn_items()
        times.append(time.perf_counter() - t0)
    assert float(np.median(times)) < 0.100, [round(t * 1000) for t in times]


def test_cached_sketch_draws_what_the_whole_set_evaluates_at_each_frame(qtbot, tmp_path):
    sketch, track = _sketch(qtbot, tmp_path, 600, "dtheta")
    full = _library_set()
    for frame in (0, 255, 256, 300, 599, 97):
        sketch.set_cursor_frame(frame)
        items = sketch.drawn_items()
        ev = evaluate(full, track, FPS, geometry_frames=(frame,))
        expected = [g for g in ev.geometry["dtheta_6"]]
        seen, want = set(), []
        for g in expected:
            if (g.kind, g.label) not in seen:
                seen.add((g.kind, g.label))
                want.append((g.kind, g.label, g.xy[0]))
        got = [(i.kind, i.label, i.xy) for i in items if i.kind != "axis"]
        assert [(k, label) for k, label, _ in got] == [(k, label) for k, label, _ in want]
        assert all(np.allclose(a, b, equal_nan=True) for (_, _, a), (_, _, b) in zip(got, want))
        assert sketch.value_text() == f"dtheta_6 = {ev.traces['dtheta_6'][frame]:.1f} deg/s"


def test_cursor_moves_inside_a_block_evaluate_nothing(qtbot, tmp_path, monkeypatch):
    sketch, _ = _sketch(qtbot, tmp_path, 600, "theta")
    sketch.set_cursor_frame(10)
    sketch.drawn_items()
    calls = []
    real = sketch_module.evaluate
    monkeypatch.setattr(sketch_module, "evaluate", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    for frame in (11, 50, 200, 12):
        sketch.set_cursor_frame(frame)
        sketch.drawn_items()
    assert calls == []
    sketch.set_cursor_frame(400)  # the next block
    sketch.drawn_items()
    assert calls == [1]
