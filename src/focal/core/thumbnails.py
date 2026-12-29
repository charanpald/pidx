"""Atomic thumbnail writes and regeneration after cache eviction."""

from __future__ import annotations

import os
import re
import tempfile
import uuid
from pathlib import Path

from PIL import Image, ImageOps
from PySide6.QtGui import QImage

from focal.core.videos import video_thumbnail
from focal.database.store import Photo

CACHE_MARKER = ".focal-thumbnail-cache"


def ensure_cache(path: Path, adopt_legacy: bool = False) -> None:
    """Validate or initialize a managed thumbnail directory without adopting unrelated files."""
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    marker = path / CACHE_MARKER
    if marker.is_file() and marker.read_text() == "Focal thumbnail cache v1\n":
        return
    entries = list(path.iterdir())
    if entries and (
        not adopt_legacy
        or any(
            not re.fullmatch(r"[0-9a-f]{64}\.jpg", item.name) or item.is_symlink()
            for item in entries
        )
    ):
        raise ValueError("Choose an empty cache directory or an existing pidx thumbnail cache")
    temporary = path / (".cache-marker-" + uuid.uuid4().hex)
    temporary.write_text("Focal thumbnail cache v1\n")
    temporary.replace(marker)


def save_thumbnail(image: Image.Image, path: Path) -> None:
    """Write a bounded JPEG preview atomically outside the catalog database."""
    ensure_cache(path.parent)
    image.thumbnail((512, 512))
    descriptor, name = tempfile.mkstemp(prefix=".thumbnail-", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            image.convert("RGB").save(stream, format="JPEG", quality=85)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_thumbnail(photo: Photo) -> QImage:
    """Read or regenerate a thumbnail in a worker before publishing its icon."""
    path = Path(photo.thumbnail)
    image = QImage(str(path))
    if image.isNull():
        current = Path(photo.path).stat()
        if current.st_size != photo.size or current.st_mtime_ns != photo.mtime_ns:
            raise OSError("Photo changed; rescan the library to update its thumbnail")
        if photo.is_video:
            with video_thumbnail(Path(photo.path)) as frame:
                save_thumbnail(frame, path)
        else:
            with Image.open(photo.path) as source:
                source.draft("RGB", (512, 512))
                save_thumbnail(ImageOps.exif_transpose(source), path)
        image = QImage(str(path))
    if not image.isNull():
        # Track actual access for cache eviction, without changing cache modification time.
        stat = path.stat()
        import time

        os.utime(path, ns=(time.time_ns(), stat.st_mtime_ns))
    return image
