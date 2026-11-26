"""Picklable module-level job functions for JobRunner tests (spawned processes import this module)."""

from __future__ import annotations

import os
import time

from fintrack.core.types import Progress


def add(progress, cancel, a, b):
    return a + b


def pid(progress, cancel):
    return os.getpid()


def slow_count(progress, cancel, n, delay):
    """Sleep `delay` per step, report progress after each, stop early on cancel; return steps done."""
    done = 0
    for i in range(n):
        if cancel.cancelled:
            break
        time.sleep(delay)
        done = i + 1
        progress(Progress((i + 1) / n, f"step {i + 1}"))
    return done


def boom(progress, cancel):
    raise ValueError("boom")


def _noop():
    return 41


def spawn_child(progress, cancel):
    """Start a spawn child process from inside the job, wait for it, return its exit code."""
    import multiprocessing

    proc = multiprocessing.get_context("spawn").Process(target=_noop)
    proc.start()
    proc.join(60)
    return proc.exitcode


class Unpicklable(Exception):
    def __init__(self, payload):
        super().__init__("unpicklable failure")
        self.payload = payload  # a lambda: cannot be pickled


def raise_unpicklable(progress, cancel):
    raise Unpicklable(lambda: 1)


def return_unpicklable(progress, cancel):
    return lambda: 1


def exit_hard(progress, cancel):
    os._exit(7)


def ignore_cancel_sleep(progress, cancel):
    time.sleep(60)


def heartbeat(progress, cancel, hb_path, pid_path):
    """Ignore cancel; write the pid once and a heartbeat every 0.2 s for up to 120 s."""
    with open(pid_path, "w") as f:
        f.write(str(os.getpid()))
    for _ in range(600):
        with open(hb_path, "w") as f:
            f.write(str(time.time()))
        time.sleep(0.2)


def coop_heartbeat(progress, cancel, hb_path, pid_path):
    """Like heartbeat, but honours cancel; runs for up to 60 s."""
    with open(pid_path, "w") as f:
        f.write(str(os.getpid()))
    for _ in range(300):
        if cancel.cancelled:
            break
        with open(hb_path, "w") as f:
            f.write(str(time.time()))
        time.sleep(0.2)
    return "stopped"


def _fail_on_load():
    raise ValueError("cannot be rebuilt in the parent")


class FailsToUnpickle:
    """Pickles fine in the job process; unpickling in the parent raises."""

    def __reduce__(self):
        return (_fail_on_load, ())


def return_fails_to_unpickle(progress, cancel):
    return FailsToUnpickle()


def fake_annotate(progress, cancel, videos, model, output_dir, settings, device=None, delay=0.2):
    """Stand-in for run_annotation: per video write `<stem>_fintrack.csv` (one line), report progress like
    annotate_videos, sleep `delay`, honour cancel (the cancelled video is reported failed and the run stops)."""
    from pathlib import Path

    from fintrack.core.annotate import VideoResult

    n = len(videos)
    results = []
    for i, (path, _recipe) in enumerate(videos):
        time.sleep(delay)
        if cancel.cancelled:
            results.append(VideoResult(Path(path), False, error="cancelled"))
            break
        progress(Progress((i + 0.5) / n, f"Video {i + 1}/{n} {Path(path).name}"))
        out = Path(output_dir) / f"{Path(path).stem}_fintrack.csv"
        out.write_text("frame,x,y\n")
        results.append(VideoResult(Path(path), True, (out,)))
        progress(Progress((i + 1) / n, f"Video {i + 1}/{n} {Path(path).name}: done"))
    return results


def boom_any(progress, cancel, *args, **kwargs):
    raise ValueError("boom")


def fake_annotate_slow_second(progress, cancel, videos, model, output_dir, settings, device=None):
    """Like fake_annotate, but video 1 finishes at once and video 2 waits (up to 30 s) for cancel."""
    from pathlib import Path

    from fintrack.core.annotate import VideoResult

    n = len(videos)
    results = []
    for i, (path, _recipe) in enumerate(videos):
        if i > 0:
            for _ in range(300):
                if cancel.cancelled:
                    break
                time.sleep(0.1)
            if cancel.cancelled:
                results.append(VideoResult(Path(path), False, error="cancelled"))
                break
        out = Path(output_dir) / f"{Path(path).stem}_fintrack.csv"
        out.write_text("frame,x,y\n")
        results.append(VideoResult(Path(path), True, (out,)))
        progress(Progress((i + 1) / n, f"Video {i + 1}/{n} {Path(path).name}: done"))
    return results


def loss_burst(progress, cancel, n, gap):
    """Send `n` progress messages that each carry a loss, `gap` seconds apart."""
    for i in range(n):
        progress(Progress((i + 1) / n, f"it {i}", loss=1.0 / (i + 1)))
        time.sleep(gap)
    return n


def one_then_silence(progress, cancel, silence):
    """One non-loss message sent right after another (so it is throttled), then `silence` seconds of nothing."""
    progress(Progress(0.1, "first"))
    progress(Progress(0.2, "held"))
    time.sleep(silence)
    return "done"


def record_args(progress, cancel, videos, model, output_dir, settings, device=None, *, out_path):
    """Stand-in job that writes what it was given to `out_path` (JSON) and returns an empty result list."""
    import json

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "videos": [[str(p), r.to_dict()] for p, r in videos],
                "model": model.name,
                "output_dir": output_dir,
                "settings": settings.to_dict(),
                "device": device,
            },
            f,
        )
    return []


def _register_model(library_root, settings):
    """Write a tiny model package named `settings.name` into a temp folder and register it in the library."""
    import tempfile
    from pathlib import Path

    from fintrack.core import ModelLibrary, write_model_package

    work = Path(tempfile.mkdtemp())
    (work / "w.pt").write_bytes(b"w")
    (work / "c.yaml").write_text("x: 1\n")
    info = write_model_package(
        work / "pkg", name=settings.name, weights=work / "w.pt", config=work / "c.yaml", parent="base",
        training_data="fake fine-tune", heldout_error_px=1.5,
    )
    return ModelLibrary(library_root).register(info.path)


def fake_fine_tune(progress, cancel, project_dir, parent_name, library_root, settings, device=None):
    """Stand-in for run_fine_tune: registers a small model named settings.name; held-out error 1.234 px, parent 2.5 px."""
    from fintrack.core.finetune import FineTuneResult

    return FineTuneResult(_register_model(library_root, settings), 1.234, 2.5)


def fake_fine_tune_eval_error(progress, cancel, project_dir, parent_name, library_root, settings, device=None):
    """Like fake_fine_tune, but scoring the new model on the held-out frames failed (NaN, with the reason)."""
    from fintrack.core.finetune import FineTuneResult

    return FineTuneResult(
        _register_model(library_root, settings), float("nan"), 2.5, "scoring the new model failed: CUDA out of memory"
    )


def fake_fine_tune_losses(progress, cancel, project_dir, parent_name, library_root, settings, device=None):
    """Report 3 progress messages that carry a loss, then behave like fake_fine_tune."""
    for i in range(3):
        progress(Progress((i + 1) / 4, f"step {i}", loss=1.0 / (i + 1)))
        time.sleep(0.15)
    return fake_fine_tune(progress, cancel, project_dir, parent_name, library_root, settings, device)


def fake_fine_tune_wait(progress, cancel, project_dir, parent_name, library_root, settings, device=None):
    """Sleep (up to 60 s) until cancelled; return None like run_fine_tune does on cancel."""
    for _ in range(600):
        if cancel.cancelled:
            return None
        time.sleep(0.1)
    return None
