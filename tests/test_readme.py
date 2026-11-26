"""The README explains install, first start, importing the base model package, the desktop shortcut and settings
(ticket #14; #1)."""

from __future__ import annotations

from pathlib import Path

import pytest

README = Path(__file__).resolve().parents[1] / "README.md"


@pytest.mark.parametrize(
    "phrase",
    [
        "conda env create -f environment.yml",  # characterization when the install section already says it
        "3.0.0rc3",
        "Import",
        "zf_foundation_s4",
        "create_shortcut.py",
        "Settings",
    ],
)
def test_readme_mentions(phrase):
    assert phrase in README.read_text(encoding="utf-8")
