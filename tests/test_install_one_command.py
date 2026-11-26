"""Spec-review fix (#1, story 5): fintrack installs with one command. `conda env create -f environment.yml` also
installs fintrack itself (an editable install of the folder holding environment.yml), and the README's install steps
are that one command; `pip install -e .` is mentioned only as a note for updating."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _pip_section() -> list[str]:
    env = yaml.safe_load((REPO_ROOT / "environment.yml").read_text(encoding="utf-8"))
    sections = [d["pip"] for d in env["dependencies"] if isinstance(d, dict) and "pip" in d]
    assert len(sections) == 1
    return [str(s).strip() for s in sections[0]]


def _install_section() -> str:
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    return text.split("## Install", 1)[1].split("\n## ", 1)[0]


def test_environment_file_installs_fintrack_itself():
    assert "-e ." in _pip_section()


def test_the_editable_install_comes_after_the_dependencies():
    pip = _pip_section()
    assert pip[-1] == "-e ."  # pip resolves fintrack's own requirements against the pinned ones above it


def test_readme_install_steps_are_one_command():
    blocks = re.findall(r"```[^\n]*\n(.*?)```", _install_section(), flags=re.S)
    commands = [line.strip() for block in blocks for line in block.splitlines() if line.strip()]
    assert commands == ["conda env create -f environment.yml"]


def test_readme_mentions_pip_install_only_as_an_update_note():
    lines = [line for line in _install_section().splitlines() if "pip install -e ." in line]
    assert lines and all("update" in line.lower() for line in lines)
