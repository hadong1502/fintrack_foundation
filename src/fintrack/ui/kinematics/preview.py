"""Background evaluation for the Kinematics trace preview (spec #16, ticket #21)."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import shiboken6
from PySide6.QtCore import QObject, QTimer, Signal

from fintrack.core.kinematics import Evaluation, PoseFileEntry, VariableSet, evaluate, read_pose_file

PREVIEW_DELAY_MS = 300


class _Worker:
    """Plain-Python state shared with the worker thread; holds no Qt objects besides the done-signal owner."""

    def __init__(self) -> None:
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kinematics-preview")
        self.closed = False
        self.cache: dict[tuple, object] = {}  # only touched by the single worker thread

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.executor.shutdown(wait=False, cancel_futures=True)


def _compute(state: _Worker, variable_set, entries, emit) -> None:
    results: list = []
    errors: dict[Path, str] = {}  # the file couldn't be read
    eval_errors: dict[Path, str] = {}  # the file was read but evaluating it failed
    for entry in entries:
        if state.closed:
            return
        try:
            stat = entry.path.stat()
            key = (entry.path, entry.likelihood_cutoff, stat.st_mtime_ns, stat.st_size)
            track = state.cache.get(key)
            if track is None:
                track = read_pose_file(entry.path, entry.likelihood_cutoff)
                state.cache = {k: v for k, v in state.cache.items() if k[0] != entry.path}
                state.cache[key] = track
        except Exception as error:  # a garbage file can raise any library error  # noqa: BLE001
            errors[entry.path] = str(error)
            continue
        try:
            results.append((entry, evaluate(variable_set, track, entry.fps, entry.window, geometry_frames=())))
        except Exception as error:  # defence in depth: never blank the preview silently  # noqa: BLE001
            eval_errors[entry.path] = str(error)
    if not state.closed:
        emit(results, errors, eval_errors)


class PreviewEvaluator(QObject):
    evaluated = Signal(object)  # list[tuple[PoseFileEntry, Evaluation]], on the GUI thread
    _done = Signal(int, object, object, object)  # generation, results, read errors, evaluation errors (queued)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._state = _Worker()
        self._generation = 0
        self._inflight = 0
        self._pending: tuple[VariableSet, list[PoseFileEntry]] | None = None
        self._results: list[tuple[PoseFileEntry, Evaluation]] = []
        self._errors: dict[Path, str] = {}
        self._eval_errors: dict[Path, str] = {}
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(PREVIEW_DELAY_MS)
        self._timer.timeout.connect(self._start)
        self._done.connect(self._on_done)
        self.destroyed.connect(self._state.close)  # bound method of a plain object: safe after deletion

    def request(self, variable_set: VariableSet, entries: Sequence[PoseFileEntry]) -> None:
        if self._state.closed:
            return
        self._generation += 1
        self._pending = (variable_set, list(entries))
        self._timer.start()

    def results(self) -> list[tuple[PoseFileEntry, Evaluation]]:
        return list(self._results)

    def errors(self) -> dict[Path, str]:
        """Files that couldn't be read, with the reason."""
        return dict(self._errors)

    def evaluation_errors(self) -> dict[Path, str]:
        """Files that were read but whose evaluation failed, with the reason."""
        return dict(self._eval_errors)

    def busy(self) -> bool:
        return not self._state.closed and (self._timer.isActive() or self._inflight > 0)

    def shutdown(self) -> None:
        self._timer.stop()
        self._pending = None
        self._state.close()

    def _start(self) -> None:
        if self._pending is None or self._state.closed:
            return
        variable_set, entries = self._pending
        self._pending = None
        wanted = [e for e in entries if e.ticked and e.fps is not None and e.path.is_file()]
        generation = self._generation
        self._inflight += 1
        self._submit(generation, variable_set, wanted)

    def _submit(self, generation: int, variable_set, wanted) -> None:
        state = self._state
        signal_owner = self

        def emit(results, errors, eval_errors) -> None:
            try:
                if shiboken6.isValid(signal_owner):
                    signal_owner._done.emit(generation, results, errors, eval_errors)
            except RuntimeError:  # owner deleted between the check and the emit
                pass

        try:
            state.executor.submit(_compute, state, variable_set, wanted, emit)
        except RuntimeError:  # executor already shut down
            self._inflight -= 1

    def _on_done(self, generation: int, results, errors, eval_errors) -> None:
        self._inflight = max(0, self._inflight - 1)
        if self._state.closed or generation != self._generation:
            return
        self._results = list(results)
        self._errors = dict(errors)
        self._eval_errors = dict(eval_errors)
        self.evaluated.emit(self.results())
