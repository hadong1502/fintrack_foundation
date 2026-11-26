"""Inner-loop tests for unreadable project files."""

from __future__ import annotations

import pytest

from fintrack.core import PROJECT_FILE, Project, ProjectError


def test_open_non_utf8_file_raises_project_error_with_path(tmp_path):
    f = tmp_path / PROJECT_FILE
    f.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ProjectError) as err:
        Project.open(tmp_path)
    assert str(f) in str(err.value)
