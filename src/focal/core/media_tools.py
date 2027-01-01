"""Resolve media executables and models from explicit local setup or the host."""

import os
import shutil
from pathlib import Path

from focal.core.paths import xdg_location

WHISPER_MODEL = "ggml-base.bin"
WHISPER_LARGE_MODEL = "ggml-large-v3.bin"
WHISPER_MODEL_LABELS = {
    WHISPER_MODEL: "Whisper Base",
    WHISPER_LARGE_MODEL: "Whisper Large v3 · XL",
}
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
    """Resolve the active managed weights, with Base as the default for older setups."""
    try:
        generation = (whisper_setup_root() / "current").resolve(strict=True)
    except OSError:
        return None
    try:
        filename = (generation / "active-model").readlink().as_posix()
    except FileNotFoundError:
        filename = WHISPER_MODEL
    except OSError:
        return None
    if filename not in WHISPER_MODEL_LABELS:
        return None
    model = generation / filename
    return model if model.is_file() and not model.is_symlink() else None
