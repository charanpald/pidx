"""Provide scanner operations for the local photo catalog."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import monotonic

from PIL import ExifTags, Image, ImageOps
from sqlalchemy import Connection, select

from focal.core.metadata import extra_metadata, gps_coordinates
from focal.core.thumbnails import ensure_cache, save_thumbnail
from focal.core.videos import VIDEO_EXTENSIONS, video_metadata, video_thumbnail
from focal.database.store import Folder, Photo, Store

log = logging.getLogger(__name__)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    EXTENSIONS.update({".heic", ".heif"})
except ImportError:
    pass
EXTENSIONS.update(VIDEO_EXTENSIONS)


@dataclass(frozen=True)
class ScanProgress:
    """Report discovered, checked, indexed, and failed files during a library scan."""

    phase: str
    completed: int = 0
    total: int = 0
    indexed: int = 0
    errors: int = 0
    current: str = ""


def capture_date(metadata: dict[str, str], mtime: float) -> str:
    """Normalize valid EXIF capture time or label the filesystem-time fallback."""
    for key in ("DateTimeOriginal", "CreateDate", "DateTime"):
        value = metadata.get(key)
        if not value:
            continue
        for pattern in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
            try:
                captured = datetime.strptime(value[:19], pattern)
                metadata["CaptureDateSource"] = key
                return captured.strftime("%Y:%m:%d %H:%M:%S")
            except ValueError:
                continue
    metadata["CaptureDateSource"] = "File modification time (no valid capture date)"
    return datetime.fromtimestamp(mtime).strftime("%Y:%m:%d %H:%M:%S")


def inspect_image(path: Path, cache: Path) -> dict:
    """Inspect one stable image or video and atomically create its oriented JPEG thumbnail.

    Return catalog metadata including dimensions, checksum, capture time, and validated GPS.
    Raise ``OSError`` if source size or modification time changes during inspection.
    """
    stat = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    checksum = digest.hexdigest()
    thumbnail = cache / f"{checksum}.jpg"
    is_video = path.suffix.lower() in VIDEO_EXTENSIONS
    if is_video:
        width, height, metadata = video_metadata(path)
        if not thumbnail.exists():
            with video_thumbnail(path) as frame:
                save_thumbnail(frame, thumbnail)
        gps: dict = {}
    else:
        width, height, metadata, gps = inspect_still(path, thumbnail)
        metadata.update(extra_metadata(path))
    # Do not commit a mixed snapshot if a file changed while it was being read.
    after = path.stat()
    if (after.st_size, after.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
        raise OSError("File changed during indexing; retry the scan")
    captured = capture_date(metadata, stat.st_mtime)
    latitude, longitude = gps_coordinates(gps, metadata)
    return dict(
        size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        width=width,
        height=height,
        checksum=checksum,
        thumbnail=str(thumbnail),
        metadata_json=json.dumps(metadata),
        capture=captured,
        latitude=latitude,
        longitude=longitude,
        metadata_version=1,
        is_video=is_video,
    )


def inspect_still(path: Path, thumbnail: Path) -> tuple[int, int, dict[str, str], dict]:
    """Read original image dimensions and EXIF, generating a thumbnail when needed."""
    with Image.open(path) as source:
        exif = source.getexif()
        metadata = {ExifTags.TAGS.get(k, str(k)): str(v) for k, v in exif.items()}
        # Most real camera files store capture date/lens details in the nested EXIF IFD.
        for key, value in exif.get_ifd(ExifTags.IFD.Exif).items():
            metadata[ExifTags.TAGS.get(key, str(key))] = str(value)
        gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
        for key, value in gps.items():
            metadata[ExifTags.GPSTAGS.get(key, str(key))] = str(value)
        needs_thumbnail = not thumbnail.exists()
        if source.format == "JPEG":
            width, height = source.size
            if exif.get(ExifTags.Base.Orientation) in (5, 6, 7, 8):
                width, height = height, width
            if needs_thumbnail:
                source.draft("RGB", (512, 512))
                ImageOps.exif_transpose(source, in_place=True)
        else:
            # Some decoders apply orientation during load and update the source dimensions.
            ImageOps.exif_transpose(source, in_place=True)
            width, height = source.size
        if needs_thumbnail:
            save_thumbnail(source, thumbnail)
    return width, height, metadata, gps


def _discovered_paths(
    connection: Connection,
) -> Iterator[tuple[str, int | None, str | None, int | None, int | None, bool | None, bool | None]]:
    """Read discovered paths and their current catalog state in bounded, ordered batches."""
    after = ""
    while True:
        with connection.exec_driver_sql(
            "SELECT seen.path, photos.metadata_version, photos.thumbnail, photos.size, "
            "photos.mtime_ns, photos.missing, photos.trash_emptied "
            "FROM seen LEFT JOIN photos ON photos.path=seen.path "
            "WHERE seen.path > ? ORDER BY seen.path LIMIT 200",
            (after,),
        ) as result:
            rows = result.all()
        if not rows:
            return
        yield from (
            (filename, version, thumbnail, size, mtime_ns, missing, trash_emptied)
            for filename, version, thumbnail, size, mtime_ns, missing, trash_emptied in rows
        )
        after = rows[-1][0]


def scan(
    store: Store,
    root: Path,
    cache: Path,
    cancel: threading.Event,
    progress: Callable[[str], None] = lambda _: None,
    report: Callable[[ScanProgress], None] = lambda _: None,
    *,
    register_folder: bool = True,
    reimport_emptied: bool = False,
) -> tuple[int, int]:
    """Discover and index a photo root incrementally without changing original files.

    Return ``(indexed, errors)`` and include unchanged/error files in reported progress.
    Set register_folder to false when the caller has already saved the root.
    Explicit reimports can bring back discovered photos previously emptied from Trash.
    Cancellation retains completed records and skips missing-file reconciliation. Only an
    unambiguous checksum-matched move within this root reuses a prior photo identity.
    """
    root = root.expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Import requires a directory")
    cache = cache.expanduser().resolve()
    data = Path(str(store.engine.url.database)).resolve().parent
    if root == cache or root == data:
        raise ValueError("Choose a photo directory, not pidx's data or cache directory")
    ensure_cache(cache)
    if register_folder:
        with store.session.begin() as session:
            session.merge(Folder(path=str(root)))
    processed = errors = 0
    complete = True

    def walk_error(error: OSError) -> None:
        """Record unreadable directories and prevent unsafe missing-file reconciliation."""
        nonlocal complete, errors
        complete = False
        errors += 1
        log.warning("Cannot scan directory: %s", error)

    # Discovery is spooled to SQLite, so progress has a total without a library-sized list.
    with store.engine.connect() as connection:
        connection.exec_driver_sql("DROP TABLE IF EXISTS temp.seen")
        connection.exec_driver_sql("CREATE TEMP TABLE seen (path TEXT PRIMARY KEY)")
        try:
            report(ScanProgress("Discovering"))
            discovered = 0
            last_report = monotonic()
            for directory, directories, names in os.walk(
                root, followlinks=False, onerror=walk_error
            ):
                directories[:] = [
                    name
                    for name in directories
                    if Path(directory, name).absolute() not in {cache, data}
                    and not Path(directory, name).is_symlink()
                ]
                for name in names:
                    if cancel.is_set():
                        return processed, errors
                    path = Path(directory) / name
                    if path.suffix.lower() not in EXTENSIONS or path.is_symlink():
                        continue
                    connection.exec_driver_sql(
                        "INSERT OR IGNORE INTO seen VALUES (?)", (str(path),)
                    )
                    discovered += 1
                    if discovered % 200 == 0:
                        connection.commit()
                    if monotonic() - last_report >= 0.1:
                        report(ScanProgress("Discovering", total=discovered))
                        last_report = monotonic()
            connection.commit()
            report(ScanProgress("Indexing", total=discovered))
            reported_indexed = 0
            for completed, entry in enumerate(_discovered_paths(connection), 1):
                filename, version, thumbnail, size, mtime_ns, missing, trash_emptied = entry
                if cancel.is_set():
                    return processed, errors
                path = Path(filename)
                try:
                    stat = path.stat()
                    unchanged = (
                        version == 1
                        and thumbnail is not None
                        and Path(thumbnail).parent == cache
                        and size == stat.st_size
                        and mtime_ns == stat.st_mtime_ns
                        and Path(thumbnail).exists()
                    )
                    if unchanged and (missing or (reimport_emptied and trash_emptied)):
                        with store.session.begin() as session:
                            photo = session.scalar(select(Photo).where(Photo.path == filename))
                            if photo is not None:
                                photo.missing = False
                                if reimport_emptied and photo.trash_emptied:
                                    photo.trashed = photo.trash_emptied = False
                                    processed += 1
                    if not unchanged:
                        values = inspect_image(path, cache)
                        if cancel.is_set():
                            return processed, errors
                        # Preserve identity and organization for an unambiguous move within this root.
                        move_rows = list(
                            connection.exec_driver_sql(
                                "SELECT id,path FROM photos WHERE checksum=? AND folder=? "
                                "AND path NOT IN (SELECT path FROM seen)",
                                (values["checksum"], str(root)),
                            )
                        )
                        moved = [
                            (pid, old_path)
                            for pid, old_path in move_rows
                            if not Path(old_path).exists()
                        ]
                        with store.session.begin() as session:
                            photo = session.scalar(select(Photo).where(Photo.path == str(path)))
                            if photo is None and len(moved) == 1:
                                photo = session.get(Photo, moved[0][0])
                                if photo is not None:
                                    photo.path, photo.filename = str(path), path.name
                            if photo is None:
                                photo = Photo(path=str(path), folder=str(root), filename=path.name)
                                session.add(photo)
                            for key, value in values.items():
                                setattr(photo, key, value)
                            photo.missing = False
                            if reimport_emptied and photo.trash_emptied:
                                photo.trashed = photo.trash_emptied = False
                        processed += 1
                        progress(f"Indexed {processed}: {path.name}")
                except (OSError, ValueError, Image.DecompressionBombError):
                    errors += 1
                    log.exception("Cannot index %s", path)
                if (
                    (processed > 0 and reported_indexed == 0)
                    or monotonic() - last_report >= 0.1
                    or completed == discovered
                ):
                    report(
                        ScanProgress(
                            "Indexing", completed, discovered, processed, errors, path.name
                        )
                    )
                    last_report = monotonic()
                    reported_indexed = processed
            if complete and not cancel.is_set():
                connection.exec_driver_sql(
                    "UPDATE photos SET missing=1 WHERE folder=? AND path NOT IN (SELECT path FROM seen)",
                    (str(root),),
                )
                connection.commit()
            return processed, errors
        finally:
            connection.exec_driver_sql("DROP TABLE IF EXISTS temp.seen")
            connection.commit()
