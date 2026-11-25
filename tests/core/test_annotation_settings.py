"""Acceptance tests for saved annotation settings (ticket #7 task 2; #1 user story 30 and ticket #7 defaults)."""

from __future__ import annotations

import json

import pytest
from synthetic import write_avi

from fintrack.core import DEFAULT_FILTERS, AnnotationSettings, FilterSettings, Project

SETTINGS = AnnotationSettings(
    tail_chain=False, filters=FilterSettings(0.7, "remove", 30.0, 3), labeled_video=True
)


def test_annotation_settings_round_trip():
    restored = AnnotationSettings.from_dict(json.loads(json.dumps(SETTINGS.to_dict())))
    assert restored == SETTINGS


def test_annotation_settings_unknown_key_raises():
    with pytest.raises(ValueError):
        AnnotationSettings.from_dict({"bogus": 1})


def test_annotation_settings_default_when_unset(tmp_path):
    project = Project.create(tmp_path / "proj")
    assert project.annotation_settings() == AnnotationSettings(tail_chain=True, filters=DEFAULT_FILTERS)


def test_annotation_settings_saved_in_project(tmp_path):
    project = Project.create(tmp_path / "proj")
    project.set_annotation_settings(SETTINGS)
    assert Project.open(tmp_path / "proj").annotation_settings() == SETTINGS


def test_remove_video_keeps_annotation_settings(tmp_path):
    project = Project.create(tmp_path / "proj")
    (vid,) = project.add_videos([write_avi(tmp_path / "a.avi")])
    project.set_annotation_settings(SETTINGS)
    project.remove_video(vid)
    assert Project.open(tmp_path / "proj").annotation_settings() == SETTINGS
