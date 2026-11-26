"""Round-2 R2-2 (#1): the "Give new labels more weight" checkbox on the Fine-tune panel.

Off by default; disabled (with the reason in its tooltip) when training data is "New labels only"; its state goes
into the settings of the job; the summary and estimate follow it. Fixture: 6 approved labels -> 1 for training,
5 held out; the fake replay set has 6 frames -> k = max(1, round(6 / (2 * 1))) = 3, so with the box ticked the summary
says "new labels x3" and the epoch has 1 * 3 + 6 = 9 images instead of 7 (standard replay = 8 epochs on the fake GPU:
60 + 8 * 9 * 0.5 = 96 s -> "about 2 min" against 60 + 8 * 7 * 0.5 = 88 s -> "about 1 min").
"""

from __future__ import annotations

from finetune_fakes import labeled_project, make_library
from job_helpers import fake_fine_tune

from fintrack.core import DeviceInfo, JobRunner
from fintrack.ui import FineTunePanel
from fintrack.ui.workspace import VideoWorkspace

GPU = DeviceInfo("cuda:0", "Fake GPU")
TOOLTIP = "Repeats each new label so new labels make up about a third of each epoch; each repeat is randomly transformed."


def _setup(qtbot, tmp_path, counts=(6,)):
    project, _ids = labeled_project(tmp_path, counts)
    library = make_library(tmp_path, source_project=tmp_path / "missing_source")
    runner = JobRunner()
    workspace = VideoWorkspace(project, library=library, device=GPU, selection=True, runner=runner)
    qtbot.addWidget(workspace)
    panel = FineTunePanel(workspace, library, runner, GPU)
    qtbot.addWidget(panel)
    panel.job_fn = fake_fine_tune
    panel.confirm = lambda message: True
    return runner, panel


def _choose(combo, data):
    combo.setCurrentIndex(next(i for i in range(combo.count()) if combo.itemData(i) == data))


def test_checkbox_is_there_unticked_with_its_tooltip(qtbot, tmp_path):
    runner, panel = _setup(qtbot, tmp_path)
    try:
        box = panel.weight_checkbox
        assert (box.text(), box.isChecked(), box.isEnabled(), box.toolTip()) == (
            "Give new labels more weight", False, True, TOOLTIP,
        )
    finally:
        runner.shutdown()


def test_checkbox_is_disabled_with_the_reason_for_new_labels_only(qtbot, tmp_path):
    runner, panel = _setup(qtbot, tmp_path)
    try:
        _choose(panel.data_combo, "none")
        box = panel.weight_checkbox
        assert (box.isEnabled(), "New labels only" in box.toolTip()) == (False, True)
        _choose(panel.data_combo, "replay")
        assert (box.isEnabled(), box.toolTip()) == (True, TOOLTIP)
    finally:
        runner.shutdown()


def test_ticking_updates_summary_and_estimate(qtbot, tmp_path):
    runner, panel = _setup(qtbot, tmp_path)
    try:
        before = panel.summary_label.text()
        panel.weight_checkbox.setChecked(True)
        after = panel.summary_label.text()
        assert ("new labels x" in before, "new labels x3" in after, "about 1 min" in before, "about 2 min" in after) == (
            False, True, True, True,
        )
    finally:
        runner.shutdown()


def test_the_choice_goes_into_the_job_settings(qtbot, tmp_path, monkeypatch):
    runner, panel = _setup(qtbot, tmp_path)
    submitted = []
    monkeypatch.setattr(runner, "submit", lambda name, fn, *args: submitted.append(args))
    try:
        panel.weight_checkbox.setChecked(True)
        panel.start_button.click()
        assert submitted and submitted[0][3].weight_new_labels is True
    finally:
        runner.shutdown()


def test_unticked_goes_into_the_job_settings_as_off(qtbot, tmp_path, monkeypatch):
    runner, panel = _setup(qtbot, tmp_path)
    submitted = []
    monkeypatch.setattr(runner, "submit", lambda name, fn, *args: submitted.append(args))
    try:
        panel.start_button.click()
        assert submitted and submitted[0][3].weight_new_labels is False
    finally:
        runner.shutdown()


def test_new_labels_only_never_weights_even_if_ticked_before(qtbot, tmp_path, monkeypatch):
    runner, panel = _setup(qtbot, tmp_path)
    submitted = []
    monkeypatch.setattr(runner, "submit", lambda name, fn, *args: submitted.append(args))
    try:
        panel.weight_checkbox.setChecked(True)
        _choose(panel.data_combo, "none")
        assert "new labels x" not in panel.summary_label.text()
        panel.start_button.click()
        assert submitted and submitted[0][3].weight_new_labels is False
    finally:
        runner.shutdown()


def test_readme_describes_the_weighting_option():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")
    assert ("Give new labels more weight" in text, "repeat_new" in text) == (True, True)
