"""Acceptance tests for ticket #23 (kinematics library), task 2: the variable library, part of #16 (user stories 46-52).
library() returns 24 entries, in order; each entry's definitions list its dependency rows first, then its own row, and
check clean on top of the default reference frame. Texts are the ticket's literal table; titles (Names) are the
UX round's table (user decision)."""

from __future__ import annotations

import numpy as np
import pytest

from fintrack.core.kinematics import Definition, KEYPOINT_NAMES, VariableSet, check_variable_set, library
from fintrack.core.kinematics.evaluate import evaluate
from kinematics_eval_helpers import chain_fish

TITLES = (
    "Segmented tail angle",
    "Local segment angle",
    "Inter-segment angle",
    "Cumulative tail angle",
    "Total cumulative tail angle",
    "Tail length",
    "Lateral tail position",
    "Mid-tail segmented tail angle",
    "Distal-tail segmented tail angle",
    "Mid-tail local segment angle",
    "Distal-tail local segment angle",
    "Mid-tail inter-segment angle",
    "Distal-tail inter-segment angle",
    "Angular velocity of segmented tail angle",
    "Angular velocity of local segment angle",
    "Angular velocity of inter-segment angle",
    "Angular velocity of cumulative tail angle",
    "Angular velocity of total cumulative tail angle",
    "Angular velocity of mid-tail segmented tail angle",
    "Angular velocity of distal-tail segmented tail angle",
    "Angular velocity of mid-tail local segment angle",
    "Angular velocity of distal-tail local segment angle",
    "Angular velocity of mid-tail inter-segment angle",
    "Angular velocity of distal-tail inter-segment angle",
)

THETA = "theta[i] = angle(v_inv, p_t[i] - p_sb) for i = 1..9"
GAMMA = "gamma[i] = angle(v_inv, p_t[i] - p_t[i-1]) for i = 1..9"
PHI = "phi[i] = angle(p_t[i-1] - p_t[i-2], p_t[i] - p_t[i-1]) for i = 1..9"
PHI_CUM = "Phi[i] = sum(phi[1..i]) for i = 1..9"
PHI_TOT = "Phi_tot = sum(phi[2..9])"
_CHAIN = ["p_sb"] + [f"p_t{k}" for k in range(1, 10)]
L_TEXT = "L = " + " + ".join(f"len({b} - {a})" for a, b in zip(_CHAIN[:-1], _CHAIN[1:]))
D = "D[i] = lateral(p_t[i], v_inv) / L for i = 1..9"

# Entries 1-7: the exact definition texts, dependency rows first.
ENTRY_TEXTS = (
    (THETA,),
    (GAMMA,),
    (PHI,),
    (PHI, PHI_CUM),
    (PHI, PHI_TOT),
    (L_TEXT,),
    (L_TEXT, D),
)


def _entries():
    return library()


def _all_definitions() -> tuple[Definition, ...]:
    """Every entry's definitions, deduplicated by row text in first-seen order."""
    seen: dict[str, Definition] = {}
    for entry in _entries():
        for d in entry.definitions:
            seen.setdefault(d.text, d)
    return tuple(seen.values())


def test_library_has_24_entries_in_order():
    assert tuple(e.title for e in _entries()) == TITLES


@pytest.mark.parametrize("index", range(len(TITLES)), ids=[f"{k + 1}" for k in range(len(TITLES))])
def test_every_entry_checks_clean_alone(index):
    entry = _entries()[index]
    checks = check_variable_set(VariableSet(VariableSet.default().definitions + entry.definitions))
    assert [(c.name, c.message) for c in checks if not c.ok] == []


def test_all_entries_together_check_clean():
    checks = check_variable_set(VariableSet(VariableSet.default().definitions + _all_definitions()))
    assert [(c.name, c.message) for c in checks if not c.ok] == []


def test_entry_texts():
    assert tuple(tuple(d.text for d in e.definitions) for e in _entries()[:7]) == ENTRY_TEXTS


def test_no_entry_is_pinned():
    assert [e.title for e in _entries() if any(d.pinned for d in e.definitions)] == []


def test_notes_and_descriptions_present():
    # UX round (user decision): the thesis note is gone; every entry keeps a plain one-sentence Note (description)
    entries = _entries()
    empty = [e.title for e in entries if not e.description.strip()]
    assert (empty, [e.title for e in entries if "thesis" in e.description.lower()]) == ([], [])


def _missing_p_t5_evaluation():
    """chain_fish([10]*9, T=3) with p_t5 missing at frame 1, evaluated with every library row."""
    track = chain_fish([10.0] * 9, T=3)
    track.xy[1, KEYPOINT_NAMES.index("p_t5")] = np.nan
    return evaluate(VariableSet(VariableSet.default().definitions + _all_definitions()), track, 800.0)


NAN_AT_FRAME_1 = (
    ["theta_5", "gamma_5", "gamma_6", "phi_5", "phi_6", "phi_7"]
    + [f"Phi_{k}" for k in range(5, 10)]
    + ["Phi_tot", "L"]
    + [f"D_{k}" for k in range(1, 10)]
)
FINITE_AT_FRAME_1 = ["theta_4", "gamma_4", "phi_4", "Phi_4"]


def test_missing_keypoint_gives_nan_only_where_used():
    traces = _missing_p_t5_evaluation().traces
    nan = {n: bool(np.isnan(traces[n][1])) for n in NAN_AT_FRAME_1}
    finite = {n: bool(np.isfinite(traces[n][1])) for n in FINITE_AT_FRAME_1}
    assert (nan, finite) == ({n: True for n in NAN_AT_FRAME_1}, {n: True for n in FINITE_AT_FRAME_1})


def test_missing_keypoint_leaves_other_frames_finite():
    traces = _missing_p_t5_evaluation().traces
    assert [n for n, v in traces.items() if not (np.isfinite(v[0]) and np.isfinite(v[2]))] == []
