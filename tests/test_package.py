"""Acceptance tests for the fintrack package shell (ticket #2, spec #1).

Import-isolation and thread-limit checks run in a fresh interpreter, since this test process has already
imported numpy, Qt and pytest plugins.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
THREAD_VARS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")


def _run_python(code: str, env_overrides: dict[str, str | None] | None = None) -> subprocess.CompletedProcess:
    """Run `code` in a fresh interpreter that sees the same import path as this test process."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    for key, value in (env_overrides or {}).items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120
    )


# ---------------------------------------------------------------------------------------------------------------
# Package layout and launch entry points (#1, user story 6)
# ---------------------------------------------------------------------------------------------------------------

def test_package_has_a_version_string():
    version = importlib.import_module("fintrack").__version__
    assert isinstance(version, str) and version


@pytest.mark.parametrize("module", ["fintrack.core", "fintrack.ui", "fintrack.app"])
def test_package_module_is_importable(module):
    assert importlib.import_module(module) is not None


def test_python_dash_m_fintrack_has_a_main_module():
    assert importlib.util.find_spec("fintrack.__main__") is not None


def test_app_main_is_callable():
    assert callable(importlib.import_module("fintrack.app").main)


def test_app_main_takes_optional_argv():
    main = importlib.import_module("fintrack.app").main
    params = [(p.name, p.default) for p in inspect.signature(main).parameters.values()]
    assert params == [("argv", None)]


def _load_pyproject() -> dict:
    try:
        import tomllib  # Python 3.11+
    except ModuleNotFoundError:  # pragma: no cover - Python 3.10
        import tomli as tomllib
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_fintrack_console_script_points_to_app_main():
    scripts = _load_pyproject().get("project", {}).get("scripts", {})
    assert scripts.get("fintrack") == "fintrack.app:main"


# ---------------------------------------------------------------------------------------------------------------
# Core is UI-free and loads DeepLabCut/torch lazily (#1, Implementation Decisions "Package layout")
# ---------------------------------------------------------------------------------------------------------------

def test_core_imports_without_qt_torch_or_deeplabcut():
    result = _run_python(
        "import fintrack.core, sys; "
        "print('PySide6' in sys.modules, 'torch' in sys.modules, 'deeplabcut' in sys.modules)"
    )
    assert result.stdout.strip() == "False False False", result.stderr


# ---------------------------------------------------------------------------------------------------------------
# Thread limits set before numpy is imported (#1, Implementation Decisions "Environment")
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("var", THREAD_VARS)
def test_importing_fintrack_sets_thread_limit_to_two(var):
    result = _run_python(
        f"import fintrack, os; print(os.environ.get({var!r}))",
        env_overrides={v: None for v in THREAD_VARS},
    )
    assert result.stdout.strip() == "2", result.stderr


def test_importing_fintrack_does_not_import_numpy():
    result = _run_python(
        "import fintrack, sys; print('numpy' in sys.modules)",
        env_overrides={v: None for v in THREAD_VARS},
    )
    assert result.stdout.strip() == "False", result.stderr


def test_importing_fintrack_keeps_a_preset_thread_limit():
    result = _run_python(
        "import fintrack, os; print(os.environ.get('OMP_NUM_THREADS'))",
        env_overrides={"OMP_NUM_THREADS": "4"},
    )
    assert result.stdout.strip() == "4", result.stderr


# ---------------------------------------------------------------------------------------------------------------
# Conda environment file (#1, user story 5; Implementation Decisions "Environment")
# ---------------------------------------------------------------------------------------------------------------

def _load_environment() -> dict:
    import yaml

    return yaml.safe_load((REPO_ROOT / "environment.yml").read_text(encoding="utf-8"))


def _dependency_specs(env: dict) -> list[str]:
    """All dependency strings, conda and pip, lower-cased, channel prefixes removed."""
    specs: list[str] = []
    for dep in env.get("dependencies", []) or []:
        if isinstance(dep, dict):
            specs.extend(str(d) for d in dep.get("pip", []) or [])
        else:
            specs.append(str(dep))
    return [s.split("::")[-1].strip().lower() for s in specs]


def _package_name(spec: str) -> str:
    return re.split(r"[\s=<>!~\[;]", spec, maxsplit=1)[0]


def test_environment_file_names_the_fintrack_environment():
    assert _load_environment().get("name") == "fintrack"


def test_environment_file_pins_deeplabcut_3_0_0rc3():
    specs = _dependency_specs(_load_environment())
    pinned = [s for s in specs if _package_name(s) == "deeplabcut" and re.search(r"={1,2}\s*3\.0\.0rc3\b", s)]
    assert pinned, specs


# Accepted spellings of each required package across conda and pip.
REQUIRED_PACKAGES = {
    "torch": {"torch", "pytorch"},
    "pyside6": {"pyside6"},
    "opencv": {"opencv", "py-opencv", "opencv-python", "opencv-python-headless", "opencv-contrib-python"},
    "tifffile": {"tifffile"},
    "pytest": {"pytest"},
    "pytest-qt": {"pytest-qt"},
}


@pytest.mark.parametrize("package", list(REQUIRED_PACKAGES))
def test_environment_file_lists_required_package(package):
    names = {_package_name(s) for s in _dependency_specs(_load_environment())}
    assert names & REQUIRED_PACKAGES[package], sorted(names)
