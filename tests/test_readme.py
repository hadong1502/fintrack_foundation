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


# --- Kinematics section (ticket #25, part of #16) ------------------------------------------------------------------

def _kinematics_section() -> str:
    """The text from the line `## Kinematics` up to the next line starting with `## ` (or the end of the file);
    empty when there is no such section."""
    lines = README.read_text(encoding="utf-8").splitlines()
    start = next((i for i, line in enumerate(lines) if line.strip() == "## Kinematics"), None)
    if start is None:
        return ""
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return "\n".join(lines[start:end])


def test_readme_has_kinematics_section():
    # #16 (README for lab members who don't program)
    assert _kinematics_section().strip() != ""


@pytest.mark.parametrize(
    "phrase",
    [
        "Add pose file", "likelihood", "p_sb", "v_ref", "v_inv", "p_t[-1]", "for i = 1..9", "counter-clockwise",
        "opposite", "thesis", "From library", "_kinematics.csv", "_kinematics.json", "kinematics_summary.csv",
        ".fintrack-vars", "time_ms", "in_window",
    ],
)
def test_kinematics_section_mentions(phrase):
    assert phrase in _kinematics_section()


@pytest.mark.parametrize(
    "name",
    ["angle", "mid", "dist", "lateral", "along", "at", "len", "dot", "cross", "perp", "unit", "abs", "rad", "smooth",
     "vel", "unwrap", "sum", "mean", "tmax", "tmin", "tmean", "tabsmax", "tvalue"],
)
def test_kinematics_section_lists_every_function(name):
    assert f"{name}(" in _kinematics_section()


def _formula_lines() -> list[str]:
    lines, inside, found = [], False, []
    for line in _kinematics_section().splitlines():
        if not inside and line.strip().startswith("```formulas"):
            inside = True
        elif inside and line.strip().startswith("```"):
            inside = False
        elif inside and line.strip():
            found.append(line.strip())
    return found


def test_kinematics_section_has_a_formulas_block():
    assert "```formulas" in _kinematics_section()


def test_kinematics_section_has_at_least_five_example_formulas():
    assert len(_formula_lines()) >= 5


def test_kinematics_formula_examples_check_clean():
    from fintrack.core.kinematics import VariableSet, check_variable_set
    from fintrack.core.kinematics.types import Definition

    lines = _formula_lines()
    base = VariableSet.default()
    checks = check_variable_set(VariableSet(base.definitions + tuple(Definition(t) for t in lines)))
    assert lines != [] and all(c.ok for c in checks)
