"""Time filters on pose tracks: likelihood cut-off, speed limit, gap filling."""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from fintrack.core.types import PoseTrack


@dataclass(frozen=True)
class FilterSettings:
    likelihood_cutoff: float | None = None  # None = off
    cutoff_action: str = "flag"  # "flag" | "remove"
    max_speed: float | None = None  # px per frame; None = off; faster jumps are removed
    max_gap: int = 5  # longest gap (frames) to fill by linear interpolation; 0 = no fill

    def to_dict(self) -> dict:
        """A JSON-ready dict."""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, d: dict) -> FilterSettings:
        """Inverse of to_dict. Missing keys take their defaults; unknown keys raise ValueError."""
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown filter settings: {sorted(unknown)}")
        kwargs = dict(d)
        for name in ("likelihood_cutoff", "max_speed"):
            if kwargs.get(name) is not None:
                kwargs[name] = float(kwargs[name])
        if "cutoff_action" in kwargs:
            kwargs["cutoff_action"] = str(kwargs["cutoff_action"])
        if "max_gap" in kwargs:
            kwargs["max_gap"] = int(kwargs["max_gap"])
        return cls(**kwargs)


DEFAULT_FILTERS: FilterSettings = FilterSettings(likelihood_cutoff=0.6)  # cut-off 0.6, flag; speed off
DEFAULT_MAX_SPEED: float = 50.0  # px per frame offered when the user turns the speed limit on
SPEED_REANCHOR: int = 5  # consecutive rejected-but-consistent points accepted as real motion


@dataclass(frozen=True)
class FilterResult:
    track: PoseTrack
    flags: np.ndarray  # (T, 12) bool: low likelihood, removed or filled


def apply_filters(track: PoseTrack, settings: FilterSettings) -> FilterResult:
    raise NotImplementedError("implemented by ticket #7")
