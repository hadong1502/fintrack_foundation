"""Spec-review fix M1 (#1) in the Fine-tune panel: a model registered after a held-out scoring error is reported
with the reason, and the missing error reads "n/a" instead of "nan"."""

from __future__ import annotations

from job_helpers import fake_fine_tune_eval_error
from test_finetune_panel import WAIT, _setup


def test_result_names_the_evaluation_error(qtbot, tmp_path):
    _library, runner, panel = _setup(qtbot, tmp_path, job_fn=fake_fine_tune_eval_error)
    try:
        name = panel.name_edit.text()
        with qtbot.waitSignal(panel.modelAdded, timeout=WAIT):
            panel.start_button.click()
        text = panel.result_label.text()
        assert text.startswith(f"New model {name}: n/a on 5 held-out frames (parent base: 2.50 px)")
        assert "CUDA out of memory" in text and "nan" not in text
    finally:
        runner.shutdown()
