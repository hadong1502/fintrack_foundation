"""Fix round 1 regression tests for saved annotation settings (ticket #7 task 2)."""

from __future__ import annotations

import json

import pytest
from synthetic import write_avi

from fintrack.core import DEFAULT_FILTERS, AnnotationSettings, FilterSettings, Project
from fintrack.core.project import PROJECT_FILE

SETTINGS = AnnotationSettings(tail_chain=False, filters=FilterSettings(0.7, "remove", 30.0, 3), labeled_video=True)
DEFAULTS = AnnotationSettings(filters=DEFAULT_FILTERS)


def test_remove_video_keeps_settings_when_video_id_matches_a_settings_field(tmp_path):
    project = Project.create(tmp_path / "proj")
    ids = project.add_videos([write_avi(tmp_path / "filters.avi"), write_avi(tmp_path / "tail_chain.avi")])
    assert set(ids) == {"filters", "tail_chain"}
    project.set_annotation_settings(SETTINGS)
    for vid in ids:
        project.remove_video(vid)
    assert Project.open(tmp_path / "proj").annotation_settings() == SETTINGS


@pytest.mark.parametrize(
    "bad", [5, "abc", {"filters": 5}, {"filters": None}, {"filters": {"max_gap": "x"}}, {"tail_chain": "false"}]
)
def test_corrupt_stored_settings_fall_back_to_defaults(tmp_path, bad):
    project = Project.create(tmp_path / "proj")
    path = tmp_path / "proj" / PROJECT_FILE
    data = json.loads(path.read_text(encoding="utf-8"))
    data["annotation_settings"] = bad
    path.write_text(json.dumps(data), encoding="utf-8")
    assert Project.open(tmp_path / "proj").annotation_settings() == DEFAULTS


def test_from_dict_rejects_non_bool_flags():
    with pytest.raises(ValueError):
        AnnotationSettings.from_dict({"tail_chain": "false"})


def test_filter_settings_from_dict_rejects_unknown_cutoff_action():
    with pytest.raises(ValueError):
        FilterSettings.from_dict({"cutoff_action": "drop"})
