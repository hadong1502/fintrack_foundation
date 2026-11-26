"""Picklable job fakes for the final-review panel tests (ticket #13)."""

from __future__ import annotations

import time


def fake_fine_tune_chart(progress, cancel, project_dir, parent_name, library_root, settings, device=None):
    """Report losses at the start, middle and end of training (job fractions 0.05, 0.475, 0.90), then finish."""
    from job_helpers import fake_fine_tune

    from fintrack.core.types import Progress

    for fraction, loss in ((0.05, 1.0), (0.475, 0.5), (0.90, 0.2)):
        progress(Progress(fraction, "training", loss=loss))
        time.sleep(0.15)
    return fake_fine_tune(progress, cancel, project_dir, parent_name, library_root, settings, device)
