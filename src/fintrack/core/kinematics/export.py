"""Kinematics export (spec #16, ticket #24): per-file CSV and JSON, the variable list (CSV and .fintrack-vars) and
one summary CSV, written all-or-nothing."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from fintrack import __version__
from fintrack.core.kinematics.compiler import check_variable_set, give_plain_permissions, variable_set_bytes
from fintrack.core.kinematics.types import Evaluation, KinematicsError, PoseFileEntry, RowCheck, VariableSet

SIGN_CONVENTION = "Angles are counter-clockwise on screen positive (image y pointing down is accounted for)"
VARIABLES_CSV = "kinematics_variables.csv"
VARIABLES_FILE = "kinematics_variables.fintrack-vars"
SUMMARY_CSV = "kinematics_summary.csv"


def _stems(items) -> list[str]:
    """One output stem per item, unique ignoring case (Windows file names), generated suffixes included: pose files
    a, a, a_2 give a, a_2, a_2_2."""
    used: set[str] = set()
    out = []
    for entry, _ in items:
        stem = Path(entry.path).stem
        if stem.endswith("_fintrack") and len(stem) > len("_fintrack"):
            stem = stem[: -len("_fintrack")]
        candidate, k = stem, 1
        while candidate.lower() in used:
            k += 1
            candidate = f"{stem}_{k}"
        used.add(candidate.lower())
        out.append(candidate)
    return out


def _csv_bytes(entry: PoseFileEntry, ev: Evaluation) -> bytes:
    import pandas as pd

    frames = np.asarray(ev.frames)
    n = len(frames)
    if entry.fps:
        time_ms = frames * 1000.0 / float(entry.fps)
    else:
        time_ms = np.full(n, np.nan)
    if entry.window is None:
        in_window = np.ones(n, dtype=int)
    else:
        in_window = ((frames >= entry.window[0]) & (frames <= entry.window[1])).astype(int)
    data = {"frame": frames, "time_ms": time_ms, "in_window": in_window}
    for col, values in ev.traces.items():
        data[col] = values
    return pd.DataFrame(data).to_csv(index=False, lineterminator="\n").encode("utf-8")


def _json_bytes(entry: PoseFileEntry, ev: Evaluation, variable_set: VariableSet, units: dict[str, str]) -> bytes:
    defs = variable_set.definitions
    pinned = [d.text for d in defs if d.pinned][:3]
    ref = dict(zip(("origin", "v_ref", "v_inv"), pinned))
    payload = {
        "format": "fintrack-kinematics",
        "schema_version": 1,
        "app_version": __version__,
        "source_pose_file": str(entry.path),
        "video_id": entry.video_id,
        "run_date": entry.run_date,
        "fps": entry.fps,
        "frame_window": None if entry.window is None else [int(entry.window[0]), int(entry.window[1])],
        "likelihood_cutoff": entry.likelihood_cutoff,
        "formulas": [d.text for d in defs],
        "reference_frame": ref,
        "units": units,
        "sign_convention": SIGN_CONVENTION,
        "frames_with_missing_keypoints": int(ev.frames_with_missing_keypoints),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")


def _summary_bytes(items, stems) -> bytes:
    import pandas as pd

    columns: list[str] = []
    for _, ev in items:
        for col in ev.summaries:
            if col not in columns:
                columns.append(col)
    rows = []
    for (entry, ev), stem in zip(items, stems):
        row = {"file": stem, "source_pose_file": str(entry.path)}
        for col in columns:
            row[col] = ev.summaries.get(col, np.nan)
        rows.append(row)
    frame = pd.DataFrame(rows, columns=["file", "source_pose_file", *columns])
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def _variables_bytes(variable_set: VariableSet, checks: list[RowCheck]) -> bytes:
    """One row per definition: its Name, variable, full row text, type, unit and Note."""
    import pandas as pd

    rows = [
        {"name": d.label, "variable": c.name or "", "formula": d.text,
         "type": c.value_type.value if c.value_type is not None else "", "unit": c.unit, "note": d.note}
        for d, c in zip(variable_set.definitions, checks)
    ]
    frame = pd.DataFrame(rows, columns=["name", "variable", "formula", "type", "unit", "note"])
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def export_kinematics(
    items: Sequence[tuple[PoseFileEntry, Evaluation]], variable_set: VariableSet, folder: str | os.PathLike
) -> list[Path]:
    """Write ``<stem>_kinematics.csv/.json`` per item, ``kinematics_variables.csv`` and
    ``kinematics_variables.fintrack-vars`` (the variable set, reloadable with Load) and ``kinematics_summary.csv``
    into ``folder``.

    Refused while any definition has an error. Every file is first written under a temporary name; old files
    are replaced only once all new ones are complete, and on any failure the folder is left as it was."""
    checks = check_variable_set(variable_set)
    for k, row in enumerate(checks, start=1):
        if not row.ok:
            raise KinematicsError(f"Can't export: row {k}: {row.message}")
    items = list(items)
    folder = Path(folder)
    stems = _stems(items)
    units: dict[str, str] = {}
    for _, ev in items:
        units.update(ev.units)

    payloads: list[tuple[Path, bytes]] = []
    for (entry, ev), stem in zip(items, stems):
        payloads.append((folder / f"{stem}_kinematics.csv", _csv_bytes(entry, ev)))
        payloads.append((folder / f"{stem}_kinematics.json", _json_bytes(entry, ev, variable_set, units)))
    payloads.append((folder / VARIABLES_CSV, _variables_bytes(variable_set, checks)))
    payloads.append((folder / VARIABLES_FILE, variable_set_bytes(variable_set)))
    payloads.append((folder / SUMMARY_CSV, _summary_bytes(items, stems)))

    created: list[Path] = []
    missing = folder
    while not missing.exists():
        created.append(missing)
        missing = missing.parent
    temps: list[Path] = []
    backups: list[tuple[Path, Path]] = []  # (target, backup) for old files moved aside
    placed: list[Path] = []
    current = folder
    try:
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as err:
            raise KinematicsError(f"Couldn't create the folder {folder.name}: {err.strerror or err}.") from err
        for target, data in payloads:
            current = target
            if target.is_dir():
                raise KinematicsError(f"Couldn't write {target.name}: a folder with that name is in the way.")
            fd, tmp = tempfile.mkstemp(dir=folder, prefix=target.name + ".", suffix=".tmp")
            temps.append(Path(tmp))
            give_plain_permissions(fd)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
        for (target, _), tmp in zip(payloads, temps):
            current = target
            if target.exists():
                fd, bak = tempfile.mkstemp(dir=folder, prefix=target.name + ".", suffix=".old.tmp")
                os.close(fd)
                temps.append(Path(bak))  # removed on failure if the move below never happens
                os.replace(target, bak)
                backups.append((target, Path(bak)))
            os.replace(tmp, target)
            placed.append(target)
    except BaseException as err:
        for target in placed:
            try:
                os.unlink(target)
            except OSError:
                pass
        kept: list[tuple[Path, Path]] = []  # (target, backup) whose restore failed: the backup is the only copy
        for target, bak in reversed(backups):
            try:
                os.replace(bak, target)
            except OSError:
                kept.append((target, bak))
        keep = {bak for _, bak in kept}
        for tmp in temps:
            if tmp in keep:
                continue
            try:
                os.unlink(tmp)
            except OSError:
                pass
        for d in created:  # folders this call created, now empty again
            try:
                d.rmdir()
            except OSError:
                pass
        if kept and isinstance(err, Exception):  # backups are kept on any failure; Ctrl+C etc. still propagate
            saved = "; ".join(f"the old {target.name} is saved as {bak.name}" for target, bak in kept)
            if isinstance(err, KinematicsError):
                reason = str(err)
            elif isinstance(err, OSError):
                reason = f"Couldn't write {current.name}: {err.strerror or err}."
            else:
                reason = f"Export stopped: {err}."
            raise KinematicsError(f"{reason} Couldn't put back the old files: {saved}.") from err
        if isinstance(err, KinematicsError):
            raise
        if isinstance(err, OSError):
            raise KinematicsError(f"Couldn't write {current.name}: {err.strerror or err}.") from err
        raise
    for _, bak in backups:
        try:
            os.unlink(bak)
        except OSError:
            pass
    return [target for target, _ in payloads]
