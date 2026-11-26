"""Final-review fix m5: out-of-range stored filter values fall back to the defaults like corrupt ones."""

from __future__ import annotations

import json

import pytest

from fintrack.core import DEFAULT_FILTERS, AnnotationSettings, Project
from fintrack.core.project import PROJECT_FILE


@pytest.mark.parametrize(
    "filters",
    [{"likelihood_cutoff": 1.5}, {"likelihood_cutoff": -0.1}, {"max_speed": 0}, {"max_speed": -3}, {"max_gap": -1}],
)
def test_out_of_range_stored_filters_fall_back_to_defaults(tmp_path, filters):
    Project.create(tmp_path / "proj")
    path = tmp_path / "proj" / PROJECT_FILE
    data = json.loads(path.read_text(encoding="utf-8"))
    data["annotation_settings"] = {"filters": filters}
    path.write_text(json.dumps(data), encoding="utf-8")
    assert Project.open(tmp_path / "proj").annotation_settings() == AnnotationSettings(filters=DEFAULT_FILTERS)
