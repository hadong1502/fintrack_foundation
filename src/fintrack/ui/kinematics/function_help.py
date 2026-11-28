"""The "?" function reference of the variable table (#16 UX round): one line per formula function, with an example.

This text lives only here. The README's Kinematics function table repeats it word for word (a test keeps them in
step); the formula checker's own error messages are separate.
"""

from __future__ import annotations

from typing import NamedTuple

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QPlainTextEdit, QVBoxLayout, QWidget


class FunctionHelp(NamedTuple):
    signature: str  # how the function is written, e.g. "angle(u, v)"
    returns: str  # what it gives back, in plain words
    example: str  # one full row that checks clean (with theta and phi from the library)


INTRO = (
    "In the list below u and v are vectors, p, q and a are points, and x is a number. "
    "The examples use theta and phi from the library."
)

FUNCTION_HELP: tuple[FunctionHelp, ...] = (
    FunctionHelp("angle(u, v)", "the angle from u to v in degrees, between −180 and 180; counter-clockwise on screen "
                 "is positive", "a6 = angle(v_inv, p_t6 - p_sb)"),
    FunctionHelp("mid(a, b, …)", "the point halfway between two or more points", "eyes = mid(p_eyeL, p_eyeR)"),
    FunctionHelp("dist(p, q)", "the distance between two points in px; dist(p, v) is the distance from p to the line "
                 "along v, never negative", "d9 = dist(p_sb, p_t9)"),
    FunctionHelp("lateral(p, v)", "how far p sits to the side of the line along v, in px: positive on the "
                 "counter-clockwise side", "side9 = lateral(p_t9, v_inv)"),
    FunctionHelp("along(p, v)", "how far p lies along the line of v, measured from where v starts (px)",
                 "ahead9 = along(p_t9, v_inv)"),
    FunctionHelp("at(v, a)", "the same vector v, moved to start at point a", "axis6 = at(v_inv, p_t6)"),
    FunctionHelp("len(v)", "the length of v (px)", "seg1 = len(p_t1 - p_sb)"),
    FunctionHelp("dot(u, v)", "the dot product of u and v (px²)", "push9 = dot(v_inv, p_t9 - p_sb)"),
    FunctionHelp("cross(u, v)", "the cross product of u and v (px²), positive when v points counter-clockwise from u",
                 "turn9 = cross(v_inv, p_t9 - p_sb)"),
    FunctionHelp("perp(v)", "v turned a quarter turn (90°) counter-clockwise", "side_axis = perp(v_inv)"),
    FunctionHelp("unit(v)", "v stretched or shrunk to length 1, pointing the same way", "dir = unit(v_inv)"),
    FunctionHelp("abs(x)", "x without its sign (zero or more)", "size6 = abs(theta[6])"),
    FunctionHelp("rad(x)", "x changed from degrees to radians (or from deg/s to rad/s)", "theta6_rad = rad(theta[6])"),
    FunctionHelp("smooth(x, n)", "x averaged over n neighbouring frames, centred on each frame (5 if n is left out); "
                 "empty neighbours are skipped and an empty frame stays empty", "theta6_smooth = smooth(theta[6], 5)"),
    FunctionHelp("vel(x)", "how fast x changes per second, using the file's frame rate (deg/s or px/s); an "
                 "empty frame stays empty",
                 "dtheta6 = vel(smooth(theta[6], 5))"),
    FunctionHelp("unwrap(x)", "an angle over time without the jumps at ±180°", "theta6_unwrapped = unwrap(theta[6])"),
    FunctionHelp("sum(f[a..b])", "the members a to b of family f added up in each frame (or sum(x, y, …) of numbers)",
                 "Phi_tot = sum(phi[2..9])"),
    FunctionHelp("mean(f[a..b])", "the average of members a to b of family f in each frame (or mean(x, y, …))",
                 "theta_mid = mean(theta[4..6])"),
    FunctionHelp("tmax(x)", "one number per file: the largest value in the frame window", "peak6 = tmax(theta[6])"),
    FunctionHelp("tmin(x)", "one number per file: the smallest value in the frame window", "low6 = tmin(theta[6])"),
    FunctionHelp("tmean(x)", "one number per file: the average over the frame window", "avg6 = tmean(theta[6])"),
    FunctionHelp("tabsmax(x)", "one number per file: the value farthest from zero in the frame window, sign kept",
                 "biggest6 = tabsmax(theta[6])"),
    FunctionHelp("tvalue(x, frame)", "one number per file: the value at that frame number (empty if the frame is "
                 "outside the window)", "theta6_at_100 = tvalue(theta[6], 100)"),
)


def function_help_text() -> str:
    """The whole reference as plain text: each function, what it returns, and its example."""
    blocks = [f"{h.signature}: {h.returns}.\n    Example: {h.example}" for h in FUNCTION_HELP]
    return INTRO + "\n\n" + "\n\n".join(blocks)


class FunctionHelpDialog(QDialog):
    """A non-modal window listing the formula functions."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Formula functions")
        self._view = QPlainTextEdit(function_help_text())
        self._view.setReadOnly(True)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.close)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Functions you can use in a formula:"))
        layout.addWidget(self._view, 1)
        layout.addWidget(buttons)
        self.resize(640, 560)

    def text(self) -> str:
        return self._view.toPlainText()
