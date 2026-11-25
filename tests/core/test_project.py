"""Acceptance tests for the project folder (#3): versioned JSON file, video references, autosave.

Project state is built inside each test (not in fixtures) so a stubbed method shows as a test failure.
"""

from __future__ import annotations

import json
import os
import shutil

import pytest
from synthetic import write_avi

from fintrack.core import PROJECT_FILE, Project, ProjectError, VideoError


def _read(folder):
    return json.loads((folder / PROJECT_FILE).read_text(encoding="utf-8"))


def test_create_writes_project_file_with_schema_version(tmp_path):
    folder = tmp_path / "proj"
    Project.create(folder)
    assert _read(folder)["schema_version"] == 1


def test_create_defaults_name_to_folder_name(tmp_path):
    p = Project.create(tmp_path / "my_fish_study")
    assert p.name == "my_fish_study"


def test_create_in_existing_project_raises(tmp_path):
    Project.create(tmp_path / "proj")
    with pytest.raises(ProjectError):
        Project.create(tmp_path / "proj")


def test_reopen_restores_videos_and_name(tmp_path):
    a = write_avi(tmp_path / "vids" / "a.avi")
    b = write_avi(tmp_path / "vids" / "b.avi")
    p = Project.create(tmp_path / "proj", name="Study")
    p.add_videos([a, b])
    q = Project.open(tmp_path / "proj")
    assert (q.name, [(v.video_id, v.path) for v in q.videos()]) == (
        "Study",
        [("a", a.resolve()), ("b", b.resolve())],
    )


def test_videos_are_referenced_not_copied(tmp_path):
    a = write_avi(tmp_path / "vids" / "a.avi")
    p = Project.create(tmp_path / "proj")
    p.add_videos([a])
    assert not list((tmp_path / "proj").rglob("*.avi"))


def test_add_records_metadata(tmp_path):
    a = write_avi(tmp_path / "a.avi", n=20, size=(64, 48), fps=30.0)
    p = Project.create(tmp_path / "proj")
    p.add_videos([a])
    v = p.videos()[0]
    # fps is stored by the codec as a float; 30.0 is exact for FFV1 in practice, rel=1e-3 guards float rounding only.
    assert (v.n_frames, v.width, v.height, v.fps) == (20, 64, 48, pytest.approx(30, rel=1e-3))


def test_add_same_path_twice_is_skipped(tmp_path):
    a = write_avi(tmp_path / "a.avi")
    p = Project.create(tmp_path / "proj")
    p.add_videos([a])
    assert (p.add_videos([a]), len(p.videos())) == ([], 1)


def test_same_stem_gets_unique_ids(tmp_path):
    a = write_avi(tmp_path / "a" / "fish.avi")
    b = write_avi(tmp_path / "b" / "fish.avi")
    p = Project.create(tmp_path / "proj")
    assert p.add_videos([a, b]) == ["fish", "fish_2"]


def test_add_unsupported_or_missing_adds_nothing(tmp_path):
    good = write_avi(tmp_path / "good.avi")
    p = Project.create(tmp_path / "proj")
    with pytest.raises(VideoError):
        p.add_videos([good, tmp_path / "missing.avi"])
    assert p.videos() == []


def test_missing_video_flagged_on_open(tmp_path):
    a = write_avi(tmp_path / "a.avi")
    p = Project.create(tmp_path / "proj")
    p.add_videos([a])
    shutil.move(str(a), str(tmp_path / "moved.avi"))
    q = Project.open(tmp_path / "proj")
    assert q.videos()[0].missing is True


def test_open_video_of_missing_raises_with_relocate_hint(tmp_path):
    a = write_avi(tmp_path / "a.avi")
    p = Project.create(tmp_path / "proj")
    p.add_videos([a])
    os.replace(a, tmp_path / "moved.avi")
    with pytest.raises(VideoError) as err:
        p.open_video("a")
    assert (str(a.resolve()) in str(err.value), "Relocate" in str(err.value)) == (True, True)


def test_relink_keeps_id_and_clears_missing(tmp_path):
    a = write_avi(tmp_path / "a.avi")
    p = Project.create(tmp_path / "proj")
    p.add_videos([a])
    new = tmp_path / "moved.avi"
    os.replace(a, new)
    p.relink_video("a", new)
    v = p.videos()[0]
    assert (v.video_id, v.path, v.missing) == ("a", new.resolve(), False)


def test_relink_to_nonexistent_raises(tmp_path):
    a = write_avi(tmp_path / "a.avi")
    p = Project.create(tmp_path / "proj")
    p.add_videos([a])
    with pytest.raises(VideoError):
        p.relink_video("a", tmp_path / "nowhere.avi")


def test_remove_video_drops_entry_and_its_section_data(tmp_path):
    a = write_avi(tmp_path / "a.avi")
    folder = tmp_path / "proj"
    p = Project.create(folder)
    vid = p.add_videos([a])[0]
    p._section("x")["vid"] = 1
    p._changed()
    p.remove_video(vid)
    assert "vid" not in Project.open(folder)._section("x")


def test_unknown_section_preserved_on_save(tmp_path):
    a = write_avi(tmp_path / "a.avi")
    folder = tmp_path / "proj"
    Project.create(folder)
    data = _read(folder)
    data["future_section"] = {"k": [1, 2]}
    (folder / PROJECT_FILE).write_text(json.dumps(data), encoding="utf-8")
    Project.open(folder).add_videos([a])
    assert _read(folder)["future_section"] == {"k": [1, 2]}


def test_open_non_project_folder_raises_project_error(tmp_path):
    with pytest.raises(ProjectError):
        Project.open(tmp_path)


def test_open_corrupt_json_raises_project_error(tmp_path):
    f = tmp_path / PROJECT_FILE
    f.write_text("{not json", encoding="utf-8")
    with pytest.raises(ProjectError) as err:
        Project.open(tmp_path)
    assert str(f) in str(err.value)


def test_open_newer_schema_raises_project_error(tmp_path):
    (tmp_path / PROJECT_FILE).write_text(json.dumps({"schema_version": 2, "name": "n"}), encoding="utf-8")
    with pytest.raises(ProjectError, match="newer"):
        Project.open(tmp_path)


def test_unknown_video_id_raises_key_error(tmp_path):
    p = Project.create(tmp_path / "proj")
    with pytest.raises(KeyError):
        p.video("nope")


def test_changes_saved_without_explicit_save(tmp_path):
    a = write_avi(tmp_path / "a.avi")
    folder = tmp_path / "proj"
    Project.create(folder).add_videos([a])
    assert [v.video_id for v in Project.open(folder).videos()] == ["a"]
