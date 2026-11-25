"""Adjustment recipes: per-video display and model-input adjustments, applied on read (never baked into files)."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from fintrack.core.video import VideoSource


@dataclass(frozen=True)
class AdjustmentRecipe:
    """How to adjust a video's frames before showing them or feeding them to the model. Defaults = identity."""

    brightness: float = 0.0  # added after contrast, in 8-bit grey levels, range -100..100
    contrast: float = 1.0  # gain about mid-grey 127.5, range 0.2..5
    gamma: float = 1.0  # out = 255*(in/255)**(1/gamma), range 0.2..5
    clahe: float = 0.0  # local contrast strength = CLAHE clip limit, 0 = off, range 0..10
    invert: bool = False
    motion_view: bool = False  # subtract the video's background (needs `background`)
    crop: tuple[int, int, int, int] | None = None  # (x, y, w, h) in original pixels

    def to_dict(self) -> dict:
        """A JSON-ready dict (crop becomes a list or None)."""
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        d["crop"] = None if self.crop is None else list(self.crop)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> AdjustmentRecipe:
        """Inverse of to_dict. Missing keys take their defaults; unknown keys raise ValueError."""
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown adjustment recipe settings: {sorted(unknown)}")
        kwargs = dict(d)
        for name in ("brightness", "contrast", "gamma", "clahe"):
            if name in kwargs:
                kwargs[name] = float(kwargs[name])
        for name in ("invert", "motion_view"):
            if name in kwargs:
                kwargs[name] = bool(kwargs[name])
        if kwargs.get("crop") is not None:
            kwargs["crop"] = tuple(int(v) for v in kwargs["crop"])
        return cls(**kwargs)

    def is_identity(self) -> bool:
        """True when applying the recipe leaves frames unchanged."""
        return self == AdjustmentRecipe()


def apply_recipe(frame: np.ndarray, recipe: AdjustmentRecipe, background: np.ndarray | None = None) -> np.ndarray:
    """Adjusted uint8 frame, cropped to recipe.crop if set. Never writes into `frame`.

    Order: motion view, crop, contrast+brightness, gamma, CLAHE, invert.
    """
    out = frame
    if recipe.motion_view:
        if background is None:
            raise ValueError("motion view needs a background")
        if background.shape != frame.shape:
            raise ValueError(f"background shape {background.shape} does not match frame shape {frame.shape}")
        out = cv2.absdiff(frame, background)
    if recipe.crop is not None:
        x, y, w, h = recipe.crop
        height, width = out.shape
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x >= width or y >= height:
            raise ValueError(f"crop {recipe.crop} lies outside the {width}x{height} frame")
        out = out[y : y + h, x : x + w]
    if recipe.contrast != 1.0 or recipe.brightness != 0.0 or recipe.gamma != 1.0:
        v = out.astype(np.float32)
        v = np.clip((v - 127.5) * recipe.contrast + 127.5 + recipe.brightness, 0, 255)
        v = np.clip(255.0 * (v / 255.0) ** (1.0 / recipe.gamma), 0, 255)
        out = np.rint(v).astype(np.uint8)
    if recipe.clahe > 0:
        out = cv2.createCLAHE(clipLimit=recipe.clahe, tileGridSize=(8, 8)).apply(np.ascontiguousarray(out))
    if recipe.invert:
        out = 255 - out
    return np.array(out, dtype=np.uint8, order="C", copy=True)


def compute_background(video: VideoSource, n_samples: int = 50) -> np.ndarray:
    """The video's background for motion view: 95th percentile of sampled frames, uint8 (H, W)."""
    n = video.n_frames
    indices = np.unique(np.round(np.linspace(0, n - 1, min(n_samples, n))).astype(int))
    stack = np.stack([video.frame(int(i)) for i in indices])
    return np.rint(np.percentile(stack, 95, axis=0)).astype(np.uint8)


def crop_offset(recipe: AdjustmentRecipe) -> tuple[int, int]:
    """(x, y) to add to coordinates in the cropped frame to get original pixels."""
    return (0, 0) if recipe.crop is None else (recipe.crop[0], recipe.crop[1])
