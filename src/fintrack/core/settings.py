"""Per-user application settings (device, full training set folder, default annotation settings). No Qt."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from fintrack.core.annotate import AnnotationSettings
from fintrack.core.filters import DEFAULT_FILTERS


@dataclass(frozen=True)
class AppSettings:
    device: str = "auto"  # "auto" | "cpu" | "cuda" | "cuda:N"
    full_set_dir: str | None = None
    default_annotation: AnnotationSettings = AnnotationSettings(filters=DEFAULT_FILTERS)

    def to_dict(self) -> dict:
        raise NotImplementedError

    @classmethod
    def from_dict(cls, d: dict) -> AppSettings:
        raise NotImplementedError

    def device_preference(self) -> str | None:
        """None for "auto", else the device string, for select_device."""
        raise NotImplementedError


def settings_path() -> Path:
    raise NotImplementedError


def load_settings() -> AppSettings:
    raise NotImplementedError


def save_settings(settings: AppSettings) -> None:
    raise NotImplementedError
