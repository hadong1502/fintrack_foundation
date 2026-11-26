"""Exceptions raised by the fintrack core."""

from __future__ import annotations


class FintrackError(Exception):
    """Base class of every error the core raises on purpose."""


class ProjectError(FintrackError):
    """A project folder cannot be created, opened or saved."""


class ProjectLockedError(ProjectError):
    """The project is open in another fintrack instance (a live process holds its lock file)."""


class VideoError(FintrackError):
    """A video file cannot be opened or read."""


class ModelError(FintrackError):
    """A model package is unknown, invalid or cannot be loaded."""


class ReadOnlyModelError(ModelError):
    """An attempt to change or remove the read-only base model."""


class JobBusyError(FintrackError):
    """A background job was submitted while another one is running."""


class FineTuneCancelled(FintrackError):
    """A fine-tune was cancelled before it finished; no model was registered."""
