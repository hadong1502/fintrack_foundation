"""DeepLabCut side of fine-tuning: temporary project, dataset, training config and the training run.

deeplabcut is imported only inside the functions that need it (fintrack.core imports without it).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from fintrack.core.types import ModelInfo


def build_dlc_project(root: Path, folders: Sequence[str]) -> Path:
    """Write <root>/config.yaml for the labeled-data folders already under <root>/labeled-data; returns it."""
    raise NotImplementedError("implemented by ticket #13 task 2")


def create_dataset(config: Path, heldout: set[tuple[str, str]]) -> Path:
    """Create the training dataset with `heldout` (folder, image) keys as the test split; returns the generated
    train/pytorch_config.yaml."""
    raise NotImplementedError("implemented by ticket #13 task 2")


def _cuda_total_memory_gb(device: str) -> float | None:
    """Total memory of the CUDA device in GB, None when unknown (test seam for training_batch_size)."""
    raise NotImplementedError("implemented by ticket #13 task 2")


def training_batch_size(device: str, parent_batch: int) -> int:
    """1 on cpu or a CUDA card under 10 GB, else parent_batch."""
    raise NotImplementedError("implemented by ticket #13 task 2")


def write_train_config(generated: Path, parent: ModelInfo, epochs: int, batch_size: int) -> dict:
    """Write the parent's pytorch_config edited for fine-tuning over `generated`; returns the config."""
    raise NotImplementedError("implemented by ticket #13 task 2")


def train(
    config: Path,
    device: str,
    on_step: Callable[[int, int, int, float], None],
    on_epoch: Callable[[int, float], None],
) -> Path:
    """Run DeepLabCut training; on_step(epoch, step, steps_per_epoch, loss), on_epoch(epoch, loss). Returns the
    final snapshot path."""
    raise NotImplementedError("implemented by ticket #13 task 2")
