"""Inner-loop tests for PreviewEvaluator (ticket #21, task 5)."""

from __future__ import annotations

from kinematics_pose_helpers import write_dlc

import fintrack.ui.kinematics.preview as pv
from fintrack.core.kinematics import PoseFileEntry, VariableSet
from fintrack.core.kinematics.types import Definition

A = "a = angle(v_inv, p_t6 - p_sb)"


def _vs():
    return VariableSet((Definition(A, False),))


def _entry(path, **kw):
    kw.setdefault("fps", 100.0)
    kw.setdefault("ticked", True)
    return PoseFileEntry(path=path, source="dlc", **kw)


def _run(qtbot, ev, entries):
    with qtbot.waitSignal(ev.evaluated, timeout=5000):
        ev.request(_vs(), entries)


def test_cache_hit_on_unchanged_file_and_miss_after_rewrite(qtbot, tmp_path, monkeypatch):
    calls = []
    real = pv.read_pose_file
    monkeypatch.setattr(pv, "read_pose_file", lambda *a, **k: (calls.append(a), real(*a, **k))[1])
    p = write_dlc(tmp_path / "fishA.h5")
    ev = pv.PreviewEvaluator()
    try:
        _run(qtbot, ev, [_entry(p)])
        _run(qtbot, ev, [_entry(p)])
        assert len(calls) == 1
        p.write_bytes(b"changed")  # size changes -> cache miss (the read then fails, still a read)
        _run(qtbot, ev, [_entry(p)])
        assert len(calls) == 2
    finally:
        ev.shutdown()


def test_unticked_missing_and_fps_none_entries_are_skipped(qtbot, tmp_path):
    p = write_dlc(tmp_path / "fishA.h5")
    ev = pv.PreviewEvaluator()
    try:
        entries = [
            _entry(p),
            _entry(p.with_name("fishB.h5")),  # missing
            _entry(p, ticked=False),
            _entry(p, fps=None),
        ]
        _run(qtbot, ev, entries)
        assert [e.path for e, _ in ev.results()] == [p]
    finally:
        ev.shutdown()


def test_shutdown_is_idempotent_and_drops_requests(qtbot, tmp_path):
    ev = pv.PreviewEvaluator()
    ev.request(_vs(), [])
    ev.shutdown()
    ev.shutdown()
    assert not ev.busy()
