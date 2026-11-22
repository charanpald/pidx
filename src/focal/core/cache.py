"""Evict managed thumbnails while retaining originals and sensitive AI assets."""

from __future__ import annotations

import re
from pathlib import Path

from sqlalchemy import select

from focal.core.thumbnails import CACHE_MARKER
from focal.database.store import Photo, Store


class ThumbnailCache:
    """Bound managed disk thumbnails while protecting catalog originals."""

    def __init__(self, store: Store, path: Path) -> None:
        """Restrict eviction to the supplied managed cache and consult catalog originals."""
        self.store, self.path = store, path

    def trim(self, max_bytes: int) -> tuple[int, int]:
        """Evict least-recently-used managed thumbnails until the byte limit is satisfied.

        Return ``(removed_files, freed_bytes)``. Never remove an indexed original, symlink,
        unrelated file, or private face/embedding/model asset.
        """
        if max_bytes < 0:
            raise ValueError("Cache limit cannot be negative")
        if not (self.path / CACHE_MARKER).is_file():
            return 0, 0
        files = []
        for path in self.path.iterdir():
            if (
                path.is_file()
                and not path.is_symlink()
                and re.fullmatch(r"[0-9a-f]{64}\.jpg", path.name)
            ):
                try:
                    stat = path.stat()
                    files.append((stat.st_atime_ns, path, stat.st_size))
                except FileNotFoundError:
                    continue
        total = sum(item[2] for item in files)
        removed = freed = 0
        with self.store.session() as session:
            for _, path, size in sorted(files):
                if total <= max_bytes:
                    break
                # Never treat a catalog original as a disposable cache entry.
                if (
                    session.scalar(
                        select(Photo.id).where(Photo.path == str(path.absolute())).limit(1)
                    )
                    is not None
                ):
                    continue
                try:
                    path.unlink(missing_ok=True)
                    total -= size
                    removed += 1
                    freed += size
                except OSError:
                    continue
        return removed, freed
