"""Resolve private application storage using the XDG directory conventions."""

from __future__ import annotations

import os
from pathlib import Path


def xdg_location(variable: str, fallback: str) -> Path:
    """Resolve application storage under the selected XDG root without creating it."""
    root = Path(os.environ.get(variable, "")).expanduser()
    if not root.is_absolute():
        root = Path.home() / fallback
    # The pidx rebrand retains established storage so existing libraries and weights remain available.
    return root / "focal"


def xdg_path(variable: str, fallback: str) -> Path:
    """Create and return private application storage under the selected XDG root."""
    result = xdg_location(variable, fallback)
    result.mkdir(parents=True, exist_ok=True, mode=0o700)
    result.chmod(0o700)
    return result
