"""The 12 keypoints tracked on each fish, in DeepLabCut bodypart order, and their display colours."""

from __future__ import annotations

TAIL_KEYPOINTS: tuple[str, ...] = tuple(f"tail{k}" for k in range(1, 10))
KEYPOINTS: tuple[str, ...] = ("eye_left", "eye_right", "swimbladder", *TAIL_KEYPOINTS)


def _tail_color(k: int) -> tuple[int, int, int]:
    """tail1 green to tail9 red, linear in between."""
    r = round(255 * (k - 1) / 8)
    return (r, 255 - r, 0)


# RGB 0-255: eye_left magenta, eye_right cyan, swim bladder yellow, tail green to red.
KEYPOINT_COLORS: dict[str, tuple[int, int, int]] = {
    "eye_left": (255, 0, 255),
    "eye_right": (0, 255, 255),
    "swimbladder": (255, 255, 0),
    **{f"tail{k}": _tail_color(k) for k in range(1, 10)},
}

# Skeleton edges drawn between visible keypoints: both eyes to the swim bladder, then the swim bladder down the tail.
SKELETON: tuple[tuple[str, str], ...] = (
    ("eye_left", "swimbladder"),
    ("eye_right", "swimbladder"),
    ("swimbladder", "tail1"),
    *((f"tail{k}", f"tail{k + 1}") for k in range(1, 9)),
)
