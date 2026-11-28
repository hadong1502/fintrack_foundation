"""The built-in variable library (spec #16): common tail variables as ready-to-add entries, in plain language."""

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

# variable -> (row text, Name, Note). The Name and Note become the row's Name and Note when added.
_ROWS: dict[str, tuple[str, str, str]] = {
    "theta": (_THETA, "Segmented tail angle",
              "How far each tail point has swung away from the body's midline, seen from the swim bladder."),
    "gamma": (_GAMMA, "Local segment angle",
              "Which way each small piece of the tail points, compared with the body's midline."),
    "phi": (_PHI, "Inter-segment angle",
            "How sharply the tail bends at each segment compared with the segment before it (the first segment is "
            "compared with the body's midline)."),
    "Phi": (_PHI_CUM, "Cumulative tail angle", "All the bends from the first segment up to this one, added together."),
    "Phi_tot": (_PHI_TOT, "Total cumulative tail angle",
                "How curled the whole tail is: every bend between neighbouring segments added together."),
    "L": (_L, "Tail length", "Length of the tail from the swim bladder to the tail tip, in pixels."),
    "D": (_D, "Lateral tail position",
          "How far each tail point sits to the left or right of the body's midline, as a fraction of the tail "
          "length."),
}
_GROUPS = (("mid", "Mid-tail", "4..6", "tail points 4–6 (middle of the tail)"),
           ("distal", "Distal-tail", "7..9", "tail points 7–9 (end of the tail)"))


def _group_rows() -> dict[str, tuple[str, str, str]]:
    """theta_mid ... phi_distal: the mean of a family over the middle or the end of the tail."""
    rows = {}
    for fam in ("theta", "gamma", "phi"):
        fam_name = _ROWS[fam][1].lower()
        for kind, word, rng, where in _GROUPS:
            rows[f"{fam}_{kind}"] = (f"{fam}_{kind} = mean({fam}[{rng}])", f"{word} {fam_name}",
                                     f"Average of the {fam_name} over {where}.")
    return rows


_ROWS.update(_group_rows())


def _velocity(var: str) -> tuple[str, str, str]:
    """The angular-velocity row of ``var``: a 5-frame smoothing, then the rate of change per second."""
    text, name, _ = _ROWS[var]
    family = "[i]" in text.split("=", 1)[0]
    lower = name[0].lower() + name[1:]
    row = (f"d{var}[i] = vel(smooth({var}[i], 5)) for i = 1..9" if family
           else f"d{var} = vel(smooth({var}, 5))")
    return (row, f"Angular velocity of {lower}",
            f"How fast the {lower} changes, in degrees per second (smoothed over 5 frames first).")


def _definition(var: str, velocity: bool = False) -> Definition:
    text, name, note = _velocity(var) if velocity else _ROWS[var]
    return Definition(text, label=name, note=note)


def _entry(*rows: Definition) -> LibraryEntry:
    """An entry adding ``rows`` (dependency rows first); its Name and Note are those of the last row."""
    return LibraryEntry(rows[-1].label, rows, rows[-1].note)


def library() -> tuple[LibraryEntry, ...]:
    """The 24 built-in entries, in display order. Each lists its dependency rows first, then its own row."""
    deps = {"theta": (), "gamma": (), "phi": (), "Phi": ("phi",), "Phi_tot": ("phi",), "L": (), "D": ("L",)}
    groups = [f"{fam}_{kind}" for fam in ("theta", "gamma", "phi") for kind, *_ in _GROUPS]
    deps.update({g: (g.split("_")[0],) for g in groups})
    entries = [_entry(*map(_definition, (*deps[v], v))) for v in ("theta", "gamma", "phi", "Phi", "Phi_tot", "L", "D",
                                                                   *groups)]
    for v in ("theta", "gamma", "phi", "Phi", "Phi_tot", *groups):
        entries.append(_entry(*map(_definition, (*deps[v], v)), _definition(v, velocity=True)))
    return tuple(entries)
