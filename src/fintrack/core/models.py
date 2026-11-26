"""Model library: the model packages available on this PC (outside git), with one default and a read-only base."""

from __future__ import annotations

import json
import os
import time
import re
import shutil
import stat
import sys
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path, PurePosixPath, PureWindowsPath

from fintrack.core.errors import ModelError, ReadOnlyModelError
from fintrack.core.keypoints import KEYPOINTS
from fintrack.core.types import ModelInfo

MODEL_MANIFEST = "fintrack_model.json"
MODEL_FORMAT_VERSION = 1
BASE_MODEL_NAME = "zf_foundation_s4"

_WEIGHTS_FILE = "weights.pt"
_CONFIG_FILE = "pytorch_config.yaml"
_REPLAY_DIR = "replay"
_LIBRARY_FILE = "library.json"
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


_REPLACE_TRIES = 6
_REPLACE_DELAY_S = 0.2  # doubles after every failed try


def _check_name(name: object) -> str:
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise ModelError(
            f"invalid model name {name!r}: use 1-64 letters, digits, '.', '_' or '-', starting with a letter or digit"
        )
    return name


def _check_keypoints(keypoints: object) -> list[str]:
    if (
        not isinstance(keypoints, (list, tuple))
        or not all(isinstance(k, str) for k in keypoints)
        or list(keypoints) != list(KEYPOINTS)
    ):
        raise ModelError(f"model keypoints {keypoints!r} are not the fintrack keypoints {list(KEYPOINTS)!r}")
    return list(keypoints)


def _rmtree(path: Path) -> None:
    """Remove a folder even if it holds read-only files (Windows refuses otherwise)."""

    def _onerror(func, p, _exc):
        os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
        func(p)

    if path.exists():
        shutil.rmtree(path, onerror=_onerror)


def _make_read_only(folder: Path) -> None:
    for dirpath, _dirs, files in os.walk(folder):
        for f in files:
            os.chmod(os.path.join(dirpath, f), stat.S_IREAD)


def write_model_package(
    dest: str | os.PathLike,
    *,
    name: str,
    weights: str | os.PathLike,
    config: str | os.PathLike,
    keypoints: Sequence[str] = KEYPOINTS,
    parent: str | None = None,
    created: str | None = None,
    training_data: str = "",
    settings: Mapping | None = None,
    heldout_error_px: float | None = None,
    is_base: bool = False,
    replay_dir: str | os.PathLike | None = None,
) -> ModelInfo:
    """Create the package folder `dest` (must not exist) and return its record."""
    _check_name(name)
    kp = _check_keypoints(keypoints)
    dest = Path(dest)
    if dest.exists():
        raise ModelError(f"cannot write model package: {dest} already exists")
    for label, src in (("weights", weights), ("config", config)):
        if not Path(src).is_file():
            raise ModelError(f"cannot write model package: {label} file {src} not found")
    if replay_dir is not None and not Path(replay_dir).is_dir():
        raise ModelError(f"cannot write model package: replay folder {replay_dir} not found")
    created = created or datetime.now().isoformat(timespec="seconds")
    manifest = {
        "format_version": MODEL_FORMAT_VERSION, "name": name, "parent": parent, "created": created,
        "keypoints": kp, "training_data": training_data, "settings": dict(settings or {}),
        "heldout_error_px": heldout_error_px, "is_base": bool(is_base),
        "weights": _WEIGHTS_FILE, "config": _CONFIG_FILE, "replay": _REPLAY_DIR if replay_dir is not None else None,
    }
    dest.mkdir(parents=True)
    try:
        shutil.copyfile(weights, dest / _WEIGHTS_FILE)
        shutil.copyfile(config, dest / _CONFIG_FILE)
        if replay_dir is not None:
            shutil.copytree(replay_dir, dest / _REPLAY_DIR)
        (dest / MODEL_MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    except Exception:
        _rmtree(dest)
        raise
    return read_model_info(dest)


def read_model_info(package_dir: str | os.PathLike) -> ModelInfo:
    """Validate a package folder; ModelError if invalid."""
    folder = Path(package_dir)
    manifest_path = folder / MODEL_MANIFEST
    if not manifest_path.is_file():
        raise ModelError(f"{folder} is not a model package: {MODEL_MANIFEST} is missing")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ModelError(f"{manifest_path} cannot be read: {exc}") from exc
    if not isinstance(data, dict):
        raise ModelError(f"{manifest_path} is not a manifest (expected a JSON object)")
    version = data.get("format_version")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise ModelError(f"{manifest_path} has no valid format_version")
    if version > MODEL_FORMAT_VERSION:
        raise ModelError(
            f"model package format {version} is newer than this app supports ({MODEL_FORMAT_VERSION}); update fintrack"
        )
    name = _check_name(data.get("name"))
    kp = _check_keypoints(data.get("keypoints"))
    for key, default in (("weights", _WEIGHTS_FILE), ("config", _CONFIG_FILE)):
        rel = data.get(key, default)
        if not isinstance(rel, str) or not rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ModelError(f"{manifest_path}: invalid {key} path {rel!r}")
        if not (folder / rel).is_file():
            raise ModelError(f"model package {name!r} is missing its {key} file ({rel})")
    settings = data.get("settings", {})
    if not isinstance(settings, dict):
        raise ModelError(f"{manifest_path}: settings must be an object")
    heldout = data.get("heldout_error_px")
    if heldout is not None and (isinstance(heldout, bool) or not isinstance(heldout, (int, float))):
        raise ModelError(f"{manifest_path}: heldout_error_px must be a number or null")
    created = data.get("created", "")
    training_data = data.get("training_data", "")
    parent = data.get("parent")
    is_base = data.get("is_base", False)
    if not isinstance(created, str):
        raise ModelError(f"{manifest_path}: created must be a string")
    if not isinstance(training_data, str):
        raise ModelError(f"{manifest_path}: training_data must be a string")
    if parent is not None and not isinstance(parent, str):
        raise ModelError(f"{manifest_path}: parent must be a string or null")
    if not isinstance(is_base, bool):
        raise ModelError(f"{manifest_path}: is_base must be true or false")
    return ModelInfo(
        name=name, path=folder, keypoints=tuple(kp), parent=parent, created=created, training_data=training_data,
        settings=settings, heldout_error_px=heldout, is_base=is_base,
    )


def default_library_path() -> Path:
    env = os.environ.get("FINTRACK_MODEL_LIBRARY")
    if env:
        return Path(env)
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "fintrack" / "models"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "fintrack" / "models"
    return Path.home() / ".local" / "share" / "fintrack" / "models"


def _safe_extract(zip_path: Path, target: Path) -> None:
    """Extract `zip_path` into `target`, refusing any member that would land outside it."""
    try:
        with zipfile.ZipFile(zip_path) as zf:
            target.mkdir(parents=True, exist_ok=True)
            target_resolved = target.resolve()
            for member in zf.namelist():
                parts = PurePosixPath(member.replace("\\", "/")).parts
                if (
                    PureWindowsPath(member).is_absolute()
                    or PureWindowsPath(member).drive
                    or PurePosixPath(member).is_absolute()
                    or ".." in parts
                ):
                    raise ModelError(f"unsafe path {member!r} in {zip_path.name}; refusing to import")
                resolved = (target / member).resolve()
                if resolved != target_resolved and target_resolved not in resolved.parents:
                    raise ModelError(f"unsafe path {member!r} in {zip_path.name}; refusing to import")
            zf.extractall(target)
    except zipfile.BadZipFile as exc:
        raise ModelError(f"{zip_path} is not a valid zip file: {exc}") from exc


def _package_root(extracted: Path) -> Path:
    """Package files at the zip root, or inside exactly one top-level folder."""
    if (extracted / MODEL_MANIFEST).is_file():
        return extracted
    entries = [e for e in extracted.iterdir() if e.name != "__MACOSX"]
    if len(entries) == 1 and entries[0].is_dir() and (entries[0] / MODEL_MANIFEST).is_file():
        return entries[0]
    raise ModelError(f"zip is not a model package: {MODEL_MANIFEST} not found at its root or in one top-level folder")


class ModelLibrary:
    root: Path

    def __init__(self, root: str | os.PathLike | None = None):
        self.root = Path(root) if root is not None else default_library_path()

    # --- reading ---------------------------------------------------------------------------------------------

    def list(self) -> list[ModelInfo]:
        models = []
        if self.root.is_dir():
            for entry in self.root.iterdir():
                if not entry.is_dir() or entry.name.startswith("."):
                    continue
                try:
                    info = read_model_info(self.root / entry.name)
                except ModelError:
                    continue
                if info.name == entry.name:
                    models.append(info)
        models.sort(key=lambda m: (not m.is_base, m.created, m.name))
        return models

    def get(self, name: str) -> ModelInfo:
        """ModelError if unknown."""
        for info in self.list():
            if info.name == name:
                return info
        raise ModelError(f"unknown model {name!r}")

    def _stored_default(self) -> str | None:
        try:
            data = json.loads((self.root / _LIBRARY_FILE).read_text(encoding="utf-8"))
            value = data.get("default")
        except (OSError, ValueError, AttributeError):
            return None
        return value if isinstance(value, str) else None

    def _store_default(self, name: str | None) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / (_LIBRARY_FILE + ".tmp")
        tmp.write_text(json.dumps({"default": name}), encoding="utf-8")
        os.replace(tmp, self.root / _LIBRARY_FILE)

    def default(self) -> ModelInfo | None:
        models = self.list()
        stored = self._stored_default()
        for info in models:
            if info.name == stored:
                return info
        for info in models:
            if info.is_base:
                return info
        return None

    def set_default(self, name: str) -> None:
        self.get(name)
        self._store_default(name)

    # --- importing and exporting -----------------------------------------------------------------------------

    def _install(self, package_dir: Path, *, allow_base: bool) -> ModelInfo:
        """Validate `package_dir`, then move it to `<root>/<name>` (same volume: it sits inside the root)."""
        info = read_model_info(package_dir)
        if info.is_base and not allow_base:
            raise ModelError(f"{info.name!r} is a base model package; only the base model builder makes those")
        final = self.root / info.name
        if final.exists():
            raise ModelError(f"a model named {info.name!r} is already in the library; nothing was changed")
        self._move_in(package_dir, final)
        if info.is_base:
            _make_read_only(final)
        return read_model_info(final)

    @staticmethod
    def _move_in(source: Path, final: Path) -> None:
        """os.replace, retried on PermissionError (a scanner or indexer may briefly hold a handle on a fresh copy)."""
        delay = _REPLACE_DELAY_S
        for attempt in range(_REPLACE_TRIES):
            try:
                os.replace(source, final)
                return
            except PermissionError:
                if attempt == _REPLACE_TRIES - 1:
                    raise
                time.sleep(delay)
                delay *= 2

    def import_package(self, path: str | os.PathLike) -> ModelInfo:
        """Import a model package from a folder or a .zip."""
        return self._import(Path(path), allow_base=True)

    def _import(self, source: Path, *, allow_base: bool) -> ModelInfo:
        if not source.exists():
            raise ModelError(f"{source} does not exist")
        if not source.is_dir() and source.suffix.lower() != ".zip":
            raise ModelError(f"{source} is neither a folder nor a .zip file")
        self.root.mkdir(parents=True, exist_ok=True)
        temp = Path(tempfile.mkdtemp(prefix=".import-", dir=self.root))
        try:
            if source.is_dir():
                staged = temp / "pkg"
                shutil.copytree(source, staged)
            else:
                _safe_extract(source, temp / "x")
                staged = _package_root(temp / "x")
            return self._install(staged, allow_base=allow_base)
        except OSError as exc:
            raise ModelError(f"cannot import {source}: {exc}") from exc
        finally:
            _rmtree(temp)

    def export_package(self, name: str, dest: str | os.PathLike) -> Path:
        """Write the package as a .zip and return its path."""
        info = self.get(name)
        dest = Path(dest)
        zip_path = dest if dest.suffix.lower() == ".zip" else dest / f"{name}.zip"
        try:
            zip_path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for dirpath, _dirs, files in os.walk(info.path):
                    for f in sorted(files):
                        full = Path(dirpath) / f
                        zf.write(full, (Path(name) / full.relative_to(info.path)).as_posix())
        except OSError as exc:
            zip_path.unlink(missing_ok=True)
            raise ModelError(f"cannot export {name!r} to {zip_path}: {exc}") from exc
        return zip_path

    # --- changing --------------------------------------------------------------------------------------------

    def remove(self, name: str) -> None:
        """ReadOnlyModelError for the base model."""
        info = self.get(name)
        if info.is_base:
            raise ReadOnlyModelError(f"{name!r} is the base model and cannot be removed")
        _rmtree(info.path)
        if self._stored_default() == name:
            self._store_default(None)

    def register(self, package_dir: str | os.PathLike) -> ModelInfo:
        """Adopt a freshly built package (fine-tune)."""
        return self._import(Path(package_dir), allow_base=False)

    def replay_set(self, name: str) -> Path | None:
        """Folder of replay frames + labels; base model only."""
        info = self.get(name)
        try:
            data = json.loads((info.path / MODEL_MANIFEST).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        rel = data.get("replay")
        if not rel:
            return None
        folder = info.path / rel
        return folder if folder.is_dir() else None
