"""Explicit, per-user desktop integration; never runs automatically."""

from __future__ import annotations

import os
import tempfile
from importlib.resources import files
from pathlib import Path

APP_ID = "io.github.pidx.img"


def desktop_entry(command: list[str]) -> str:
    """Build a desktop entry with escaped executable arguments and stable application identity."""

    def quote(value: str) -> str:
        """Escape one literal argument for Desktop Entry string and Exec parsing."""
        if any(char in value for char in "\n\r\0"):
            raise ValueError("Desktop command contains an invalid character")
        # Desktop Entry string escaping is applied before Exec argument unquoting.
        value = value.replace("%", "%%")
        for character in ("\\", '"', "`", "$"):
            value = value.replace(character, "\\" + character)
        return '"' + value.replace("\\", "\\\\") + '"'

    return (
        "[Desktop Entry]\nType=Application\nName=pidx\n"
        "Comment=Organize and search your local photo library\n"
        f"Exec={' '.join(quote(argument) for argument in command)}\nIcon=pidx\n"
        "Terminal=false\nCategories=Graphics;Photography;\nStartupNotify=true\n"
        "StartupWMClass=pidx\n"
    )


def install_desktop(data_home: Path, command: list[str]) -> list[Path]:
    """Atomically install the explicitly requested per-user launcher and application icon."""
    targets = {
        data_home / "applications" / f"{APP_ID}.desktop": desktop_entry(command).encode(),
        data_home
        / "icons/hicolor/scalable/apps/pidx.svg": files("focal")
        .joinpath("resources/pidx.svg")
        .read_bytes(),
    }
    for destination, content in targets.items():
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(dir=destination.parent, prefix=".focal-install-")
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(content)
            temporary.chmod(0o644)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return list(targets)
