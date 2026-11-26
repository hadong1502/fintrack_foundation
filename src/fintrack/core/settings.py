"""Per-user application settings (device, full training set folder, default annotation settings). No Qt."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from fintrack.core.annotate import AnnotationSettings
from fintrack.core.filters import DEFAULT_FILTERS, validate_filters

_DEVICE = re.compile(r"auto|cpu|cuda(:\d+)?")


@dataclass(frozen=True)
class AppSettings:
    device: str = "auto"  # "auto" | "cpu" | "cuda" | "cuda:N"
    full_set_dir: str | None = None
    default_annotation: AnnotationSettings = AnnotationSettings(filters=DEFAULT_FILTERS)

    def to_dict(self) -> dict:
        a = self.default_annotation
        return {
            "device": self.device,
            "full_set_dir": self.full_set_dir,
            "default_annotation": {"tail_chain": a.tail_chain, "filters": a.filters.to_dict()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> AppSettings:
        """Missing keys take defaults, unknown keys are ignored, an invalid value falls back for that field."""
        defaults = cls()
        if not isinstance(d, dict):
            return defaults
        device = d.get("device", defaults.device)
        if not isinstance(device, str) or not _DEVICE.fullmatch(device):
            device = defaults.device
        folder = d.get("full_set_dir")
        if not isinstance(folder, str) or not folder:
            folder = None
        annotation = defaults.default_annotation
        raw = d.get("default_annotation")
        if isinstance(raw, dict):
            try:
                parsed = AnnotationSettings.from_dict(
                    {k: raw[k] for k in ("tail_chain", "filters") if k in raw}
                )
                validate_filters(parsed.filters)
                annotation = parsed
            except (TypeError, ValueError, AttributeError):
                pass
        return cls(device=device, full_set_dir=folder, default_annotation=annotation)

    def device_preference(self) -> str | None:
        """None for "auto", else the device string, for select_device."""
        return None if self.device == "auto" else self.device


def settings_path() -> Path:
    env = os.environ.get("FINTRACK_SETTINGS")
    if env:
        return Path(env)
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "fintrack" / "settings.json"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "fintrack" / "settings.json"
    return Path.home() / ".local" / "share" / "fintrack" / "settings.json"


def load_settings() -> AppSettings:
    """The saved settings; defaults when the file is missing or unreadable. Never raises."""
    try:
        data = json.loads(settings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return AppSettings()
    return AppSettings.from_dict(data)


def save_settings(settings: AppSettings) -> None:
    """Write atomically (temp file in the same folder, then os.replace); creates the folder."""
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(settings.to_dict(), f, indent=2)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
