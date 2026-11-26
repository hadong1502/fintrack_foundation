"""Create a desktop shortcut "fintrack.lnk" that starts the app (Windows).

    python scripts/create_shortcut.py [--dest FOLDER] [--dry-run]

Run it inside the fintrack environment: the shortcut starts that environment's pythonw.exe with `-m fintrack`.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

NAME = "fintrack.lnk"


def _quote(text: str) -> str:
    """A PowerShell single-quoted string."""
    return "'" + text.replace("'", "''") + "'"


def _pythonw() -> Path:
    exe = Path(sys.executable)
    candidate = exe.with_name("pythonw.exe")
    return candidate if candidate.is_file() or exe.name.lower() != "python.exe" else exe.with_name("pythonw.exe")


def _desktop() -> Path:
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "[Environment]::GetFolderPath('Desktop')"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout.strip()
        if out:
            return Path(out)
    except (OSError, subprocess.SubprocessError):
        pass
    return Path.home() / "Desktop"


def powershell_command(dest: Path) -> str:
    target = _pythonw()
    link = dest / NAME
    return (
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut(" + _quote(str(link)) + "); "
        "$s.TargetPath = " + _quote(str(target)) + "; "
        "$s.Arguments = '-m fintrack'; "
        "$s.WorkingDirectory = " + _quote(str(Path.home())) + "; "
        "$s.Description = 'fintrack'; "
        "$s.Save()"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a desktop shortcut that starts fintrack.")
    parser.add_argument("--dest", type=Path, help="folder for fintrack.lnk (default: your Desktop)")
    parser.add_argument("--dry-run", action="store_true", help="print the PowerShell command and do nothing")
    args = parser.parse_args(argv)

    if sys.platform != "win32":
        print("The shortcut script is for Windows. Start fintrack with:  python -m fintrack")
        return 1
    dest = args.dest if args.dest is not None else _desktop()
    command = powershell_command(dest)
    if args.dry_run:
        print(command)
        return 0
    dest.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Could not create the shortcut: {result.stderr.strip() or result.stdout.strip()}")
        return 1
    print(f"Created {dest / NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
