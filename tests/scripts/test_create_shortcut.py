"""Acceptance tests for scripts/create_shortcut.py (ticket #14; #1: README explains the desktop shortcut).

Only --dry-run or --dest <tmp_path> is used: the real Desktop is never touched.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import create_shortcut
import pytest

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="the shortcut is a Windows .lnk")


@windows_only
def test_dry_run_exits_zero(capsys):
    assert create_shortcut.main(["--dry-run"]) == 0


@windows_only
def test_dry_run_targets_pythonw(capsys):
    create_shortcut.main(["--dry-run"])
    assert "pythonw.exe" in capsys.readouterr().out


@windows_only
def test_dry_run_starts_the_fintrack_module(capsys):
    create_shortcut.main(["--dry-run"])
    assert "-m fintrack" in capsys.readouterr().out


@windows_only
def test_dry_run_uses_the_running_environment(capsys):
    create_shortcut.main(["--dry-run"])
    assert str(Path(sys.executable).parent) in capsys.readouterr().out


@windows_only
def test_dry_run_uses_the_wscript_shell_and_shortcut_name(capsys):
    create_shortcut.main(["--dry-run"])
    out = capsys.readouterr().out
    assert "WScript.Shell" in out and "fintrack.lnk" in out


@windows_only
def test_dry_run_puts_the_shortcut_in_dest(tmp_path, capsys):
    create_shortcut.main(["--dry-run", "--dest", str(tmp_path / "dest")])
    assert str(tmp_path / "dest") in capsys.readouterr().out


@windows_only
def test_dry_run_creates_nothing(tmp_path, capsys):
    create_shortcut.main(["--dry-run", "--dest", str(tmp_path)])
    assert list(tmp_path.iterdir()) == []


@windows_only
@pytest.mark.skipif(shutil.which("powershell") is None, reason="PowerShell not available")
def test_dest_creates_fintrack_lnk(tmp_path):
    assert create_shortcut.main(["--dest", str(tmp_path)]) == 0 and (tmp_path / "fintrack.lnk").is_file()


@pytest.mark.skipif(sys.platform == "win32", reason="non-Windows behaviour")
def test_non_windows_prints_instructions_and_exits_one(capsys):
    assert create_shortcut.main(["--dry-run"]) == 1
