"""The built-in variable library (spec #16): the thesis tail variables as ready-to-add entries."""

from __future__ import annotations

from fintrack.core.kinematics.types import Definition, LibraryEntry

_OPP = "Opposite sign: "
_THETA = "theta[i] = angle(v_inv, p_t[i] - p_sb) for i = 1..9"
_GAMMA = "gamma[i] = angle(v_inv, p_t[i] - p_t[i-1]) for i = 1..9"
_PHI = "phi[i] = angle(p_t[i-1] - p_t[i-2], p_t[i] - p_t[i-1]) for i = 1..9"
_PHI_CUM = "Phi[i] = sum(phi[1..i]) for i = 1..9"
_PHI_TOT = "Phi_tot = sum(phi[2..9])"
_CHAIN = ["p_sb"] + [f"p_t{k}" for k in range(1, 10)]
_L = "L = " + " + ".join(f"len({b} - {a})" for a, b in zip(_CHAIN[:-1], _CHAIN[1:]))
_D = "D[i] = lateral(p_t[i], v_inv) / L for i = 1..9"
_GROUP_NOTE = "Mean over tail4–6 (mid) or tail7–9 (distal). Opposite sign to the thesis values."
_VEL_NOTE = "Thesis δX: a 5-frame rolling mean, then the gradient over time, in deg/s. Opposite sign to the thesis values."


def _entry(title: str, rows: tuple[str, ...], description: str, note: str) -> LibraryEntry:
    return LibraryEntry(title, tuple(Definition(r) for r in rows), description, note)


def library() -> tuple[LibraryEntry, ...]:
    """The 24 built-in entries, in display order. Each lists its dependency rows first, then its own row."""
    entries = [
        _entry("Segmented tail angle θ_i", (_THETA,),
               "How far each tail point has swung away from the body axis, seen from the swim bladder.",
               "Thesis θ_i (i = 1..9). Opposite sign: theta_i = −thesis θ_i."),
        _entry("Local segment angle γ_i", (_GAMMA,),
               "The direction of each short piece of the tail, measured against the body axis.",
               "Thesis γ_i as in the thesis code and figure: the segment ending at tail i (the thesis equation uses "
               "the segment starting at tail i). Opposite sign: gamma_i = −thesis γ_i."),
        _entry("Inter-segment angle φ_i", (_PHI,),
               "How much the tail bends at each joint between two neighbouring pieces.",
               "Indexed by tail segment: thesis φ_i (joint at tail i, i = 1..8) is phi_(i+1), opposite sign: "
               "phi_(i+1) = −thesis φ_i. phi_1 is segment 1 against v_inv (p_t[-1] = p_sb − v_inv)."),
        _entry("Cumulative tail angle Φ_i", (_PHI, _PHI_CUM),
               "The total bend of the tail from the body axis out to each tail point, adding up the joint angles.",
               "The thesis code's cumulative angle (θ_1 plus the inter-segment angles before tail k). Opposite "
               "sign: Phi_k = −thesis Φ_k. Equals γ_k up to whole turns."),
        _entry("Total cumulative tail angle Φ_tot", (_PHI, _PHI_TOT),
               "The overall bend of the tail, adding up all the joint angles along it.",
               "Thesis Φ_tot = sum of thesis φ_1..φ_8. Opposite sign: Phi_tot = −thesis Φ_tot."),
        _entry("Tail length L", (_L,),
               "The length of the tail skeleton, from the swim bladder to the tip, in pixels.",
               "Thesis L, the skeleton length from the swim bladder to tail9. Same value."),
        _entry("Lateral tail position D_i", (_L, _D),
               "How far each tail point sits to the side of the body axis, as a fraction of tail length.",
               "Thesis D_i. Opposite sign: D_i = −thesis D_i."),
    ]
    rows = {1: (_THETA,), 2: (_GAMMA,), 3: (_PHI,), 4: (_PHI, _PHI_CUM), 5: (_PHI, _PHI_TOT)}
    fam_titles = {"theta": "θ", "gamma": "γ", "phi": "φ"}
    fam_row = {"theta": _THETA, "gamma": _GAMMA, "phi": _PHI}
    fam_what = {
        "theta": "swing away from the body axis",
        "gamma": "local segment direction",
        "phi": "bend at the joints",
    }
    group_entries = []
    for fam in ("theta", "gamma", "phi"):
        for kind, rng, word in (("mid", "4..6", "Mid"), ("distal", "7..9", "Distal")):
            name = f"{fam}_{kind}"
            row = f"{name} = mean({fam}[{rng}])"
            where = "middle" if kind == "mid" else "far end"
            group_entries.append((
                name,
                _entry(f"{word}-tail {fam_titles[fam]}", (fam_row[fam], row),
                       f"The average {fam_what[fam]} over the {where} of the tail, as one number per frame.",
                       _GROUP_NOTE),
            ))
    entries += [e for _, e in group_entries]

    def vel(title: str, deps: tuple[str, ...], var: str, what: str) -> LibraryEntry:
        return _entry(f"Angular velocity of {title}", deps + (f"d{var} = vel(smooth({var}, 5))",),
                      f"How fast {what} is changing, in degrees per second.", _VEL_NOTE)

    for fam, sym in (("theta", "θ_i"), ("gamma", "γ_i"), ("phi", "φ_i")):
        r = rows[{"theta": 1, "gamma": 2, "phi": 3}[fam]]
        entries.append(_entry(f"Angular velocity of {sym}", r + (f"d{fam}[i] = vel(smooth({fam}[i], 5)) for i = 1..9",),
                              f"How fast each {fam_what[fam]} value is changing, in degrees per second.", _VEL_NOTE))
        if fam == "phi":
            entries.append(_entry("Angular velocity of Φ_i", rows[4] + ("dPhi[i] = vel(smooth(Phi[i], 5)) for i = 1..9",),
                                  "How fast the cumulative tail angle at each tail point is changing, in degrees per second.",
                                  _VEL_NOTE))
    entries.append(vel("Φ_tot", rows[5], "Phi_tot", "the overall tail bend"))
    for name, e in group_entries:
        kind = "mid" if name.endswith("_mid") else "distal"
        fam = name.split("_")[0]
        entries.append(_entry(f"Angular velocity of {kind}-tail {fam_titles[fam]}",
                              tuple(d.text for d in e.definitions) + (f"d{name} = vel(smooth({name}, 5))",),
                              f"How fast the average {fam_what[fam]} over the "
                              f"{'middle' if kind == 'mid' else 'far end'} of the tail is changing, in degrees per second.",
                              _VEL_NOTE))
    return tuple(entries)
