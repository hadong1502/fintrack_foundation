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
            if kwargs["cutoff_action"] not in ("flag", "remove"):
                raise ValueError(f"cutoff_action must be 'flag' or 'remove', got {kwargs['cutoff_action']!r}")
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


def validate_filters(settings: FilterSettings) -> None:
    """ValueError when a setting is out of range (the check apply_filters runs first)."""
    if settings.cutoff_action not in ("flag", "remove"):
        raise ValueError(f"cutoff_action must be 'flag' or 'remove', got {settings.cutoff_action!r}")
    c = settings.likelihood_cutoff
    if c is not None and not (0.0 <= c <= 1.0):
        raise ValueError(f"likelihood_cutoff must be in [0, 1], got {c}")
    if settings.max_speed is not None and not settings.max_speed > 0:
        raise ValueError(f"max_speed must be > 0, got {settings.max_speed}")
    if settings.max_gap < 0:
        raise ValueError(f"max_gap must be >= 0, got {settings.max_gap}")


def _speed_rejects(frames: np.ndarray, pts: np.ndarray, max_speed: float) -> np.ndarray:
    """Boolean mask of rows of one keypoint (pts (T, 2), NaN = missing) rejected by the speed limit."""
    rejected = np.zeros(len(pts), dtype=bool)
    anchor = -1
    run: list[int] = []

    def fast(a: int, b: int) -> bool:
        d = float(np.hypot(pts[b, 0] - pts[a, 0], pts[b, 1] - pts[a, 1]))
        return d / float(frames[b] - frames[a]) > max_speed

    for i in np.flatnonzero(~np.isnan(pts).any(axis=1)):
        if anchor < 0:
            anchor = i
        elif not fast(anchor, i):
            anchor = i  # a pending run stays rejected
            run = []
        else:
            rejected[i] = True
            if run and not fast(run[-1], i):
                run.append(i)
            else:
                run = [i]
            if len(run) >= SPEED_REANCHOR:
                rejected[run] = False
                anchor = run[-1]
                run = []
    return rejected


def _fill_gaps(frames: np.ndarray, xy: np.ndarray, max_gap: int) -> np.ndarray:
    """Mask of filled rows, filling xy (T, 2) of one keypoint in place."""
    filled = np.zeros(len(xy), dtype=bool)
    missing = np.isnan(xy).any(axis=1)
    T = len(xy)
    i = 0
    while i < T:
        if not missing[i]:
            i += 1
            continue
        j = i
        while j < T and missing[j]:
            j += 1
        if i > 0 and j < T and j - i <= max_gap:
            t = frames[i:j].astype(float)
            for d in range(2):
                xy[i:j, d] = np.interp(t, [frames[i - 1], frames[j]], [xy[i - 1, d], xy[j, d]])
            filled[i:j] = True
        i = j
    return filled


def apply_filters(track: PoseTrack, settings: FilterSettings) -> FilterResult:
    """Likelihood cut-off, then speed limit (with re-anchoring), then gap fill. The input is not modified."""
    validate_filters(settings)
    frames = np.array(track.frames)
    xy = np.array(track.xy, dtype=float)
    lik = np.array(track.likelihood, dtype=float)
    flags = np.zeros(lik.shape, dtype=bool)

    if settings.likelihood_cutoff is not None:
        with np.errstate(invalid="ignore"):
            low = np.isfinite(lik) & (lik < settings.likelihood_cutoff)
        flags |= low
        if settings.cutoff_action == "remove":
            xy[low] = np.nan
            lik[low] = np.nan

    if settings.max_speed is not None:
        for k in range(xy.shape[1]):
            rej = _speed_rejects(frames, xy[:, k], settings.max_speed)
            xy[rej, k] = np.nan
            lik[rej, k] = np.nan
            flags[rej, k] = True
        if settings.max_gap > 0:
            for k in range(xy.shape[1]):
                filled = _fill_gaps(frames, xy[:, k], settings.max_gap)
                lik[filled, k] = 0.0
                flags[filled, k] = True

    return FilterResult(PoseTrack(frames=frames, xy=xy, likelihood=lik), flags)
