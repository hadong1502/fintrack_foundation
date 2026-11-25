"""Acceptance tests for review decisions in the project (ticket #11; #1 user stories 52-53, label review).

Catalogue: Project.review_decisions() -> {(video_id, frame): "approved" | "relabel" | "rejected"}; unreviewed frames
are absent. set_review_decision(video_id, frame, decision | None) persists at once; None clears; another string is a
ValueError; an unknown video id is a KeyError. approved_labels() -> {video_id: {frame: Pose}} holds only frames that
are labeled now AND approved.
"""

from __future__ import annotations

import numpy as np
import pytest
from synthetic import write_avi

from fintrack.core import KEYPOINTS, Pose, Project

ATOL = 1e-9  # float64 through h5 is exact


def _pose(dx=0.0) -> Pose:
    xy = np.full((len(KEYPOINTS), 2), np.nan)
    xy[0], xy[1], xy[2] = (15 + dx, 26), (15 + dx, 22), (25 + dx, 24)
    for k in range(1, 10):
        xy[2 + k] = (25 + dx + 3 * k, 24)
    return Pose(xy=xy)


def _project(tmp_path):
    project = Project.create(tmp_path / "proj")
    a, b = project.add_videos([write_avi(tmp_path / "a.avi", n=20), write_avi(tmp_path / "b.avi", n=20)])
    project.save_labels(a, {3: _pose(), 7: _pose(1.0), 9: _pose(2.0)})
    project.save_labels(b, {5: _pose(3.0)})
    return project, a, b


def _same(a: Pose, b: Pose):
    np.testing.assert_allclose(a.xy, b.xy, atol=ATOL, equal_nan=True)


def test_no_decisions_initially(tmp_path):
    project, _a, _b = _project(tmp_path)
    assert project.review_decisions() == {}


@pytest.mark.parametrize("decision", ["approved", "rejected", "relabel"])
def test_set_decision_is_reported(tmp_path, decision):
    project, a, _b = _project(tmp_path)
    project.set_review_decision(a, 3, decision)
    assert project.review_decisions() == {(a, 3): decision}


def test_decisions_are_per_frame_and_per_video(tmp_path):
    project, a, b = _project(tmp_path)
    project.set_review_decision(a, 3, "approved")
    project.set_review_decision(a, 7, "rejected")
    project.set_review_decision(b, 5, "relabel")
    assert project.review_decisions() == {(a, 3): "approved", (a, 7): "rejected", (b, 5): "relabel"}


def test_set_decision_overwrites_previous(tmp_path):
    project, a, _b = _project(tmp_path)
    project.set_review_decision(a, 3, "approved")
    project.set_review_decision(a, 3, "rejected")
    assert project.review_decisions() == {(a, 3): "rejected"}


def test_none_clears_the_decision(tmp_path):
    project, a, _b = _project(tmp_path)
    project.set_review_decision(a, 3, "approved")
    project.set_review_decision(a, 7, "approved")
    project.set_review_decision(a, 3, None)
    assert project.review_decisions() == {(a, 7): "approved"}


def test_none_on_unreviewed_frame_is_a_noop(tmp_path):
    project, a, _b = _project(tmp_path)
    project.set_review_decision(a, 3, None)
    assert project.review_decisions() == {}


def test_decisions_survive_reopening_the_project(tmp_path):
    project, a, b = _project(tmp_path)
    project.set_review_decision(a, 3, "approved")
    project.set_review_decision(b, 5, "relabel")
    assert Project.open(project.folder).review_decisions() == {(a, 3): "approved", (b, 5): "relabel"}


def test_cleared_decision_stays_cleared_after_reopening(tmp_path):
    project, a, _b = _project(tmp_path)
    project.set_review_decision(a, 3, "approved")
    project.set_review_decision(a, 3, None)
    assert Project.open(project.folder).review_decisions() == {}


def test_invalid_decision_raises_value_error(tmp_path):
    project, a, _b = _project(tmp_path)
    with pytest.raises(ValueError):
        project.set_review_decision(a, 3, "maybe")


def test_invalid_decision_changes_nothing(tmp_path):
    project, a, _b = _project(tmp_path)
    project.set_review_decision(a, 3, "approved")
    with pytest.raises(ValueError):
        project.set_review_decision(a, 3, "Approved")
    assert project.review_decisions() == {(a, 3): "approved"}


def test_unknown_video_raises_key_error(tmp_path):
    project, _a, _b = _project(tmp_path)
    with pytest.raises(KeyError):
        project.set_review_decision("nope", 3, "approved")


def test_review_decisions_returns_a_copy(tmp_path):
    project, a, _b = _project(tmp_path)
    project.set_review_decision(a, 3, "approved")
    project.review_decisions()[(a, 7)] = "approved"
    assert project.review_decisions() == {(a, 3): "approved"}


def test_approved_labels_empty_without_decisions(tmp_path):
    project, _a, _b = _project(tmp_path)
    assert project.approved_labels() == {}


def test_approved_labels_holds_only_approved_frames(tmp_path):
    project, a, b = _project(tmp_path)
    project.set_review_decision(a, 3, "approved")
    project.set_review_decision(a, 7, "rejected")
    project.set_review_decision(a, 9, "relabel")  # frame 9 of a and frame 5 of b stay out
    out = project.approved_labels()
    assert {v: sorted(frames) for v, frames in out.items()} == {a: [3]}


def test_approved_labels_returns_the_saved_pose(tmp_path):
    project, a, _b = _project(tmp_path)
    project.set_review_decision(a, 7, "approved")
    _same(project.approved_labels()[a][7], _pose(1.0))


def test_approved_labels_spans_videos(tmp_path):
    project, a, b = _project(tmp_path)
    project.set_review_decision(a, 3, "approved")
    project.set_review_decision(b, 5, "approved")
    out = project.approved_labels()
    assert {v: sorted(frames) for v, frames in out.items()} == {a: [3], b: [5]}


def test_approved_labels_omits_videos_without_an_approved_frame(tmp_path):
    project, a, b = _project(tmp_path)
    project.set_review_decision(b, 5, "approved")
    project.set_review_decision(a, 3, "rejected")
    assert list(project.approved_labels()) == [b]


def test_unreviewed_frames_are_not_approved(tmp_path):
    project, a, _b = _project(tmp_path)
    project.set_review_decision(a, 3, "approved")
    assert 7 not in project.approved_labels()[a]


def test_approved_frame_no_longer_labeled_is_ignored(tmp_path):
    project, a, _b = _project(tmp_path)
    project.set_review_decision(a, 3, "approved")
    project.set_review_decision(a, 7, "approved")
    project.save_labels(a, {7: _pose(1.0), 9: _pose(2.0)})  # frame 3 unlabeled
    assert sorted(project.approved_labels()[a]) == [7]


def test_approved_labels_after_reopening(tmp_path):
    project, a, _b = _project(tmp_path)
    project.set_review_decision(a, 3, "approved")
    out = Project.open(project.folder).approved_labels()
    assert sorted(out[a]) == [3]
    _same(out[a][3], _pose())


def test_approved_labels_reflects_edited_poses(tmp_path):
    project, a, _b = _project(tmp_path)
    project.set_review_decision(a, 3, "approved")
    project.save_labels(a, {3: _pose(5.0), 7: _pose(1.0)})
    _same(project.approved_labels()[a][3], _pose(5.0))


def test_resaving_labels_keeps_the_relabel_decision(tmp_path):
    # #11 decision: a re-saved frame stays "relabel" until it is approved again in the grid.
    project, a, _b = _project(tmp_path)
    project.set_review_decision(a, 3, "relabel")
    project.save_labels(a, {3: _pose(5.0), 7: _pose(1.0)})
    assert project.review_decisions()[(a, 3)] == "relabel"
