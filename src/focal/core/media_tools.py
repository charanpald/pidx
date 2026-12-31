"""Resolve media executables and models from explicit local setup or the host."""

import os
import shutil
from pathlib import Path

from focal.core.paths import xdg_location

WHISPER_MODEL = "ggml-base.bin"
MEDIA_EXECUTABLES = {
    "whisper-cli": Path("whisper/whisper-cli"),
    "ffmpeg": Path("ffmpeg/bin/ffmpeg"),
    "ffprobe": Path("ffmpeg/bin/ffprobe"),
}


def whisper_setup_root() -> Path:
    """Locate per-user Whisper downloads separately from the catalog and original files."""
    return xdg_location("XDG_DATA_HOME", ".local/share") / "whisper-setup"


def media_executable(name: str) -> str | None:
    """Prefer the activated local setup and fall back to a manually installed command."""
    installed = whisper_setup_root() / "current" / MEDIA_EXECUTABLES[name]
    if installed.is_file() and os.access(installed, os.X_OK):
        return str(installed.resolve())
    return shutil.which(name)


def installed_whisper_model() -> Path | None:
    """Return the default model only if a complete setup has published it locally."""
    model = whisper_setup_root() / "current" / WHISPER_MODEL
    return model.resolve() if model.is_file() else None
