"""The built-in variable library (spec #16): the thesis tail variables as ready-to-add entries."""

from __future__ import annotations

from fintrack.core.kinematics.types import Definition, LibraryEntry

_THETA = "theta[i] = angle(v_inv, p_t[i] - p_sb) for i = 1..9"
_GAMMA = "gamma[i] = angle(v_inv, p_t[i] - p_t[i-1]) for i = 1..9"
_PHI = "phi[i] = angle(p_t[i-1] - p_t[i-2], p_t[i] - p_t[i-1]) for i = 1..9"
_PHI_CUM = "Phi[i] = sum(phi[1..i]) for i = 1..9"
_PHI_TOT = "Phi_tot = sum(phi[2..9])"
_CHAIN = ["p_sb"] + [f"p_t{k}" for k in range(1, 10)]
_L = "L = " + " + ".join(f"len({b} - {a})" for a, b in zip(_CHAIN[:-1], _CHAIN[1:]))
_D = "D[i] = lateral(p_t[i], v_inv) / L for i = 1..9"

_PER_FRAME = (
    "These are per-frame traces; the thesis's mid/distal features were per-bout summaries over the C1 window "
    "(bout variables are a separate follow-up)."
)
_VEL_UNITS = (
    "fintrack gives deg/s, while the thesis code's angular velocity defaulted to rad/s (multiply by π/180 to compare)."
)

# (family, title symbol, family row, what it measures, thesis tails for mid, thesis tails for distal)
_FAMILIES = (
    ("theta", "θ", _THETA, "swing away from the body axis", "tail4–6", "tail7–9"),
    ("gamma", "γ", _GAMMA, "local segment direction", "tail4–6", "tail7–9"),
    ("phi", "φ", _PHI, "bend at the joints", "tail3–5", "tail6–8"),
)


def _entry(title: str, rows: tuple[str, ...], description: str, note: str) -> LibraryEntry:
    return LibraryEntry(title, tuple(Definition(r) for r in rows), description, note)


def _group_note(fam: str, kind: str, mid_tails: str, distal_tails: str) -> str:
    tails = mid_tails if kind == "mid" else distal_tails
    if fam == "phi":
        lo = "phi_4..6" if kind == "mid" else "phi_7..9"
        mapping = f"fintrack {lo} is the thesis φ at {tails}, opposite sign."
    else:
        mapping = f"Mean over the thesis {tails} values, opposite sign to the thesis."
    return f"{mapping} {_PER_FRAME}"


def _vel_note(extra: str = "") -> str:
    return (
        "Thesis δX: a 5-frame rolling mean, then the gradient over time. Opposite sign to the thesis. "
        f"{_VEL_UNITS} {extra}"
    ).strip()


def library() -> tuple[LibraryEntry, ...]:
    """The 24 built-in entries, in display order. Each lists its dependency rows first, then its own row."""
    cumulative_rows = (_PHI, _PHI_CUM)
    total_rows = (_PHI, _PHI_TOT)
    entries = [
        _entry("Segmented tail angle θ_i", (_THETA,),
               "How far each tail point has swung away from the body axis, seen from the swim bladder.",
               "Thesis θ_i. The thesis text lists i = 1..8; the thesis code and fintrack cover 1..9. "
               "Opposite sign: theta_i = −thesis θ_i."),
        _entry("Local segment angle γ_i", (_GAMMA,),
               "The direction of each short piece of the tail, measured against the body axis.",
               "Thesis γ_i as in the thesis code and figure: the segment ending at tail i (the thesis equation uses "
               "the segment starting at tail i). Opposite sign: gamma_i = −thesis γ_i."),
        _entry("Inter-segment angle φ_i", (_PHI,),
               "How much the tail bends where each piece meets the one before it.",
               "Indexed by tail segment: phi_(i+1) = −thesis φ_i for i = 1..8 (opposite sign; thesis φ_i is the joint "
               "at tail i). phi_1 is segment 1 against v_inv (p_t[-1] = p_sb − v_inv) and equals theta_1 and gamma_1."),
        _entry("Cumulative tail angle Φ_i", cumulative_rows,
               "The total bend of the tail from the body axis out to each tail point, adding up the inter-segment angles.",
               "The thesis text's Φ_i excludes θ_1 but the thesis code's includes it; fintrack follows the code "
               "(Phi_i = sum(phi[1..i])). Opposite sign: Phi_k = −thesis Φ_k. Equals γ_k up to whole turns."),
        _entry("Total cumulative tail angle Φ_tot", total_rows,
               "The overall bend of the tail, adding up all the inter-segment angles along it.",
               "Thesis Φ_tot = sum of thesis φ_1..φ_8. Opposite sign: Phi_tot = −thesis Φ_tot."),
        _entry("Tail length L", (_L,),
               "The length of the tail skeleton, from the swim bladder to the tip, in pixels.",
               "Thesis L, the skeleton length from the swim bladder to tail9. Same value."),
        _entry("Lateral tail position D_i", (_L, _D),
               "How far each tail point sits to the side of the body axis, as a fraction of tail length.",
               "Thesis D_i. Opposite sign: D_i = −thesis D_i."),
    ]
    base_rows = {"theta": (_THETA,), "gamma": (_GAMMA,), "phi": (_PHI,)}

    groups = []  # (name, family, kind, entry)
    for fam, sym, row, what, mid_tails, distal_tails in _FAMILIES:
        for kind, rng, word, where in (("mid", "4..6", "Mid", "middle"), ("distal", "7..9", "Distal", "far end")):
            name = f"{fam}_{kind}"
            groups.append((name, fam, kind, _entry(
                f"{word}-tail {sym}", (row, f"{name} = mean({fam}[{rng}])"),
                f"The average {what} over the {where} of the tail, as one number per frame.",
                _group_note(fam, kind, mid_tails, distal_tails))))
    entries += [g[3] for g in groups]

    for fam, sym, _row, what, _m, _d in _FAMILIES:
        entries.append(_entry(
            f"Angular velocity of {sym}_i", base_rows[fam] + (f"d{fam}[i] = vel(smooth({fam}[i], 5)) for i = 1..9",),
            f"How fast the {what} at each tail point is changing, in degrees per second.", _vel_note()))
    entries.append(_entry(
        "Angular velocity of Φ_i", cumulative_rows + ("dPhi[i] = vel(smooth(Phi[i], 5)) for i = 1..9",),
        "How fast the cumulative tail angle at each tail point is changing, in degrees per second.", _vel_note()))
    entries.append(_entry(
        "Angular velocity of Φ_tot", total_rows + ("dPhi_tot = vel(smooth(Phi_tot, 5))",),
        "How fast the overall tail bend is changing, in degrees per second.", _vel_note()))
    syms = {fam: (sym, what) for fam, sym, _r, what, _m, _d in _FAMILIES}
    for name, fam, kind, entry in groups:
        sym, what = syms[fam]
        where = "middle" if kind == "mid" else "far end"
        # The velocity note repeats the thesis tail mapping of the group entry it builds on.
        entries.append(_entry(
            f"Angular velocity of {kind}-tail {sym}",
            tuple(d.text for d in entry.definitions) + (f"d{name} = vel(smooth({name}, 5))",),
            f"How fast the average {what} over the {where} of the tail is changing, in degrees per second.",
            _vel_note(entry.thesis_note.replace(_PER_FRAME, "").strip())))
    return tuple(entries)
