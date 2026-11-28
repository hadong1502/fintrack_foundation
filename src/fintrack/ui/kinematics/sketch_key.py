"""The fish sketch's side key and the words shown when pointing at something drawn (#16 UX round, package P2).

Plain data and text helpers only, no Qt: which symbols the key lists, what each means, which key entry a drawn name
belongs to, and the "mean of θ₄–θ₆" wording of group variables."""

from __future__ import annotations

import re

TAIL_ENTRY = "p_t1…p_t9"

# (symbol, meaning), in the order the key lists them
KEY_ENTRIES: tuple[tuple[str, str], ...] = (
    ("p_sb", "swim bladder"),
    ("p_eyeL", "left eye"),
    ("p_eyeR", "right eye"),
    (TAIL_ENTRY, "tail points 1–9 (head to tip)"),
    ("p_t[0]", "= p_sb"),
    ("p_t[-1]", "= p_sb − v_inv (in front of the swim bladder)"),
    ("origin", "the reference frame's origin (= p_sb)"),
    ("v_ref", "the reference frame's direction, swim bladder to the eyes"),
    ("v_inv", "the reference frame's direction, = −v_ref"),
)

_MEANINGS = dict(KEY_ENTRIES)
_TAIL_RE = re.compile(r"^p_t([1-9])$")

_GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "Gamma": "Γ", "delta": "δ", "Delta": "Δ", "theta": "θ", "Theta": "Θ",
    "kappa": "κ", "lambda": "λ", "mu": "μ", "phi": "φ", "Phi": "Φ", "psi": "ψ", "Psi": "Ψ", "omega": "ω",
    "Omega": "Ω",
}  # fmt: skip
_SUBSCRIPT = str.maketrans("0123456789-", "₀₁₂₃₄₅₆₇₈₉₋")


def key_for(name: str) -> str | None:
    """The key entry a drawn name belongs to ("p_t4" -> "p_t1…p_t9"), or None."""
    if name in _MEANINGS:
        return name
    if _TAIL_RE.match(name):
        return TAIL_ENTRY
    return None


def meaning(name: str) -> str | None:
    """What a keypoint or reference-frame name means ("p_t4" -> "tail point 4"), or None."""
    m = _TAIL_RE.match(name)
    if m:
        return f"tail point {m.group(1)}"
    return _MEANINGS.get(name)


def symbol(family: str) -> str:
    """A family's name as written, in its Greek letter when it is one ("theta" -> "θ", "bend" -> "bend")."""
    return _GREEK.get(family, family)


def group_label(func: str, family: str, lo: int, hi: int) -> str:
    """'mean of θ₄–θ₆' for mean(theta[4..6]); one member gives 'sum of φ₁'."""
    s = symbol(family)
    first = f"{s}{str(lo).translate(_SUBSCRIPT)}"
    if lo == hi:
        return f"{func} of {first}"
    return f"{func} of {first}–{s}{str(hi).translate(_SUBSCRIPT)}"


def member_text(text: str, var: str | None, member: int) -> str:
    """A family row's raw text with its index variable at one member: 'p_t[i] - p_sb' -> 'p_t6 - p_sb',
    'p_t[i-1]' -> 'p_t5', 'phi[i]' -> 'phi_6'."""
    if not var:
        return text
    pattern = re.compile(r"([A-Za-z][A-Za-z0-9_]*)\s*\[\s*" + re.escape(var) + r"\s*(?:([+-])\s*(\d+))?\s*\]")

    def sub(m: re.Match) -> str:
        k = member + (0 if m.group(2) is None else (int(m.group(3)) if m.group(2) == "+" else -int(m.group(3))))
        if m.group(1) == "p_t":
            return "p_sb" if k == 0 else f"p_t[{k}]" if k < 0 else f"p_t{k}"
        return f"{m.group(1)}_{k}"

    return pattern.sub(sub, text)
