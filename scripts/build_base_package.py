"""Build the base model package from the zf_foundation DeepLabCut project (read only).

Usage: python scripts/build_base_package.py --project <dlc project> --out <folder> [--shuffle 4]
       [--trainingsetindex 3] [--snapshot snapshot-012] [--replay-n 400] [--seed 0] [--heldout-error-px X]

The package is written to <out>/zf_foundation_s4. Nothing is written inside the project.
"""

from __future__ import annotations

import argparse
import pickle
import shutil
import sys
import tempfile
from pathlib import Path

try:
    import fintrack  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import yaml

from fintrack.core import BASE_MODEL_NAME, KEYPOINTS, ModelError, ModelInfo, write_model_package

SETUP_NAMES = {
    "AX_1280x960": "AX",
    "fish_236x248": "sura_236x248",
    "headfixed_640x512": "old",
}
REPLAY_SCORER = "fintrack"
MIN_QUOTA = 30


def _quotas(counts: dict[str, int], replay_n: int) -> dict[str, int]:
    total = sum(counts.values())
    quota = {
        s: min(n, max(MIN_QUOTA, round(replay_n * n / total))) for s, n in counts.items()
    }
    while sum(quota.values()) > replay_n:
        largest = max(sorted(quota), key=lambda s: quota[s])  # first of the sorted ties
        quota[largest] -= 1
    return quota


def build(
    project: Path,
    out: Path,
    shuffle: int = 4,
    trainingsetindex: int = 3,
    snapshot: str = "snapshot-012",
    replay_n: int = 400,
    seed: int = 0,
    heldout_error_px: float | None = None,
) -> ModelInfo:
    project, out = Path(project), Path(out)
    dest = out / BASE_MODEL_NAME
    if out.exists():
        raise ModelError(f"output folder {out} already exists; refusing to overwrite")

    cfg = yaml.safe_load((project / "config.yaml").read_text(encoding="utf-8"))
    if list(cfg["bodyparts"]) != list(KEYPOINTS):
        raise ModelError("project bodyparts do not match the fintrack keypoints")
    task, date, scorer = cfg["Task"], str(cfg["date"]), cfg["scorer"]
    pct = round(100 * cfg["TrainingFraction"][trainingsetindex])

    train_dir = (
        project / "dlc-models-pytorch" / "iteration-0" / f"{task}{date}-trainset{pct}shuffle{shuffle}" / "train"
    )
    weights = train_dir / f"{snapshot}.pt"
    config = train_dir / "pytorch_config.yaml"

    ds = project / "training-datasets" / "iteration-0" / f"UnaugmentedDataSet_{task}{date}"
    labels = pd.read_hdf(ds / f"CollectedData_{scorer}.h5")
    with open(ds / f"Documentation_data-{task}_{pct}shuffle{shuffle}.pickle", "rb") as fh:
        doc = pickle.load(fh)
    train_idx = list(doc[1])
    test_idx = set(doc[2])
    if test_idx & set(train_idx):
        raise ModelError("train and test indices overlap in the project")

    prov = pd.read_csv(project / "label_provenance.csv", usecols=["folder", "image", "setup"])
    setup_of = {(f, i): SETUP_NAMES.get(s, s) for f, i, s in zip(prov["folder"], prov["image"], prov["setup"])}

    train_rows = []  # (h5 position, folder, image, setup)
    for pos in train_idx:
        _, folder, image = labels.index[pos]
        train_rows.append((pos, folder, image, setup_of[(folder, image)]))

    by_setup: dict[str, list[tuple[int, str, str]]] = {}
    for pos, folder, image, setup in train_rows:
        by_setup.setdefault(setup, []).append((pos, folder, image))
    counts = {s: len(v) for s, v in by_setup.items()}
    quota = _quotas(counts, replay_n)

    rng = np.random.default_rng(seed)
    chosen: list[tuple[int, str, str, str]] = []
    for setup in sorted(by_setup):
        rows = by_setup[setup]
        pick = rng.choice(len(rows), size=quota[setup], replace=False)
        chosen.extend((*rows[k], setup) for k in sorted(pick))

    # Labels re-keyed to the fintrack scorer in KEYPOINTS order, NaN kept.
    columns = pd.MultiIndex.from_product(
        [[REPLAY_SCORER], list(KEYPOINTS), ["x", "y"]], names=["scorer", "bodyparts", "coords"]
    )
    sub = labels[scorer][list(KEYPOINTS)]
    renamed = pd.DataFrame(sub.to_numpy(dtype=float), index=labels.index, columns=columns)

    with tempfile.TemporaryDirectory() as tmp:
        replay = Path(tmp) / "replay"
        per_folder: dict[str, list[int]] = {}
        for pos, folder, image, _setup in chosen:
            dst = replay / "labeled-data" / folder / image
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(project / "labeled-data" / folder / image, dst)
            per_folder.setdefault(folder, []).append(pos)
        for folder, positions in per_folder.items():
            df = renamed.iloc[positions]
            folder_dir = replay / "labeled-data" / folder
            df.to_hdf(folder_dir / f"CollectedData_{REPLAY_SCORER}.h5", key="df_with_missing", mode="w")
            df.to_csv(folder_dir / f"CollectedData_{REPLAY_SCORER}.csv")
        pd.DataFrame(
            [(f, i, s) for _p, f, i, s in chosen], columns=["folder", "image", "setup"]
        ).to_csv(replay / "replay_index.csv", index=False)

        replay_per_setup = {s: quota[s] for s in sorted(quota)}
        return write_model_package(
            dest,
            name=BASE_MODEL_NAME,
            weights=weights,
            config=config,
            parent=None,
            is_base=True,
            training_data=(
                f"zf_foundation shuffle {shuffle} (trainset{pct}): {len(train_idx)} train frames, "
                f"{len(by_setup)} setups"
            ),
            settings={
                "source_project": str(project),
                "shuffle": shuffle,
                "snapshot": snapshot,
                "replay_n": replay_n,
                "replay_per_setup": replay_per_setup,
            },
            heldout_error_px=heldout_error_px,
            replay_dir=replay,
        )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shuffle", type=int, default=4)
    p.add_argument("--trainingsetindex", type=int, default=3)
    p.add_argument("--snapshot", default="snapshot-012")
    p.add_argument("--replay-n", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--heldout-error-px", type=float, default=None)
    a = p.parse_args(argv)
    try:
        info = build(
            a.project, a.out, a.shuffle, a.trainingsetindex, a.snapshot, a.replay_n, a.seed, a.heldout_error_px
        )
    except (ModelError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"built {info.name} at {info.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
