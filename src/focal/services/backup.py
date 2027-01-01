"""Portable catalog/asset backups and staged, restart-only restoration."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import stat
import tempfile
import threading
import uuid
import zipfile
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from sqlalchemy import select

from focal.ai.vector_index import check_cancel
from focal.database.store import Photo, Store

ASSET_COLUMNS = (("faces", "embedding_path"), ("faces", "thumbnail"), ("image_embeddings", "path"))
MAX_BACKUP_BYTES = 20 * 1024**3


def digest(path: Path) -> str:
    """Stream a file into a SHA-256 digest without materializing its bytes."""
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def safe_member(name: str) -> bool:
    """Reject absolute, aliased, and traversing ZIP member paths before extraction."""
    path = PurePosixPath(name)
    return (
        bool(path.parts)
        and name == path.as_posix()
        and not path.is_absolute()
        and ".." not in path.parts
        and "\\" not in name
    )


class BackupService:
    """Create verified portable backups and stage restart-only catalog restoration."""

    def __init__(self, store: Store) -> None:
        """Locate the private catalog and staging root without opening original photos."""
        self.store = store
        self.database = Path(str(store.engine.url.database)).absolute()
        self.root = self.database.parent

    def create(
        self,
        destination: Path,
        cancel: threading.Event,
        progress: Callable[[str], None] = lambda _: None,
        include_models: bool = False,
    ) -> None:
        """Build a verified catalog/asset ZIP and atomically replace the selected destination.

        Original photos, thumbnail caches, and rebuildable vector generations are excluded.
        Selected model weights are included only when explicitly requested. Cancellation or
        validation errors retain the prior destination; the archive uses user-only permissions.
        """
        destination = destination.expanduser().absolute()
        with self.store.session() as session:
            original = session.scalar(
                select(Photo.id).where(Photo.path == str(destination)).limit(1)
            )
        if destination.suffix.lower() != ".zip" or original is not None:
            raise ValueError("Choose a .zip backup file outside your original photos")
        if destination == self.database:
            raise ValueError("Choose a ZIP backup path, not the live database")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".backup-", dir=destination.parent) as temporary:
            temporary_root = Path(temporary)
            snapshot = temporary_root / "library.sqlite"
            progress("Taking consistent SQLite snapshot…")
            with (
                closing(sqlite3.connect(self.database)) as source,
                closing(sqlite3.connect(snapshot)) as target,
            ):
                source.backup(target)
            mapping: dict[str, str] = {}
            with closing(sqlite3.connect(snapshot)) as connection:
                tables = {
                    row[0]
                    for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    )
                }
                for table, column in ASSET_COLUMNS:
                    if table in tables:
                        for (filename,) in connection.execute(
                            f"SELECT DISTINCT {column} FROM {table}"
                        ):
                            if filename:
                                path = Path(filename)
                                prefix = "faces" if table == "faces" else "semantic"
                                mapping[filename] = (
                                    f"assets/{prefix}/{hashlib.sha256(filename.encode()).hexdigest()}{path.suffix}"
                                )
                if include_models and "settings" in tables:
                    for key, text in connection.execute(
                        "SELECT key,value FROM settings WHERE key IN ('faces','semantic')"
                    ):
                        config = json.loads(text)
                        for field in (
                            ("detector", "recognizer") if key == "faces" else ("checkpoint",)
                        ):
                            filename = config.get(field, "")
                            if filename:
                                path = Path(filename)
                                mapping[filename] = (
                                    f"assets/models/{hashlib.sha256(filename.encode()).hexdigest()}{path.suffix}"
                                )
            archive_path = temporary_root / "backup.zip"
            files = {}
            total_bytes = snapshot.stat().st_size
            if total_bytes > MAX_BACKUP_BYTES:
                raise ValueError("Backup exceeds the 20 GiB restore limit")
            with zipfile.ZipFile(
                archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3
            ) as archive:
                for index, (filename, member) in enumerate(mapping.items(), 1):
                    check_cancel(cancel)
                    path = Path(filename)
                    if not path.is_file() or path.is_symlink():
                        raise ValueError(
                            f"Required asset unavailable: {path}. Retry after indexing finishes."
                        )
                    progress(f"Backing up asset {index}/{len(mapping)}")
                    value, size = hashlib.sha256(), 0
                    with path.open("rb") as stream, archive.open(member, "w") as output:
                        for block in iter(lambda: stream.read(1024 * 1024), b""):
                            check_cancel(cancel)
                            output.write(block)
                            value.update(block)
                            size += len(block)
                            total_bytes += len(block)
                            if total_bytes > MAX_BACKUP_BYTES:
                                raise ValueError("Backup exceeds the 20 GiB restore limit")
                    files[member] = dict(sha256=value.hexdigest(), size=size)
                check_cancel(cancel)
                archive.write(snapshot, "library.sqlite")
                files["library.sqlite"] = dict(
                    sha256=digest(snapshot), size=snapshot.stat().st_size
                )
                archive.writestr(
                    "manifest.json",
                    json.dumps(
                        dict(
                            format=1,
                            created=datetime.now(UTC).isoformat(),
                            files=files,
                            paths=mapping,
                        ),
                        indent=2,
                    ),
                )
            check_cancel(cancel)
            archive_path.chmod(0o600)
            archive_path.replace(destination)
            progress(
                "Backup complete. Originals and rebuildable thumbnail/vector caches were excluded."
            )

    def prepare_restore(
        self,
        source: Path,
        cache: Path,
        cancel: threading.Event,
        progress: Callable[[str], None] = lambda _: None,
    ) -> Path:
        """Verify and stage a backup while retaining the live database until restart.

        Return the private staging directory after checking archive paths, byte limits, digests,
        SQLite integrity, and relationships. Remap external assets and retain a pre-restore
        safety snapshot. Cancellation removes incomplete staging and never replaces the live catalog.
        """
        if (self.root / "pending-restore.json").exists():
            raise ValueError("A restore is already prepared; restart pidx to apply it")
        directory = self.root / ("restore-" + uuid.uuid4().hex)
        directory.mkdir(mode=0o700)
        prepared = False
        try:
            with zipfile.ZipFile(source) as archive:
                members = archive.infolist()
                names = [item.filename for item in members]
                if len(names) != len(set(names)) or any(not safe_member(name) for name in names):
                    raise ValueError("Unsafe/duplicate backup member")
                if any(
                    stat.S_ISLNK(item.external_attr >> 16) or item.flag_bits & 1 for item in members
                ):
                    raise ValueError("Backup symlinks/encryption are unsupported")
                if sum(item.file_size for item in members) > MAX_BACKUP_BYTES:
                    raise ValueError("Backup exceeds the 20 GiB restore limit")
                manifest_info = archive.getinfo("manifest.json")
                if manifest_info.file_size > 64 * 1024**2:
                    raise ValueError("Backup manifest is too large")
                manifest = json.loads(archive.read(manifest_info))
                if manifest.get("format") != 1 or "library.sqlite" not in manifest.get("files", {}):
                    raise ValueError("Unsupported backup format")
                files = manifest["files"]
                if set(names) != set(files) | {"manifest.json"}:
                    raise ValueError("Backup members do not match the manifest")
                for index, (name, expected) in enumerate(files.items(), 1):
                    check_cancel(cancel)
                    if name != "library.sqlite" and not name.startswith("assets/"):
                        raise ValueError("Unexpected backup asset path")
                    path = directory / name
                    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                    value = hashlib.sha256()
                    size = 0
                    with archive.open(name) as stream, path.open("wb") as output:
                        for block in iter(lambda: stream.read(1024 * 1024), b""):
                            check_cancel(cancel)
                            output.write(block)
                            value.update(block)
                            size += len(block)
                    if size != expected["size"] or value.hexdigest() != expected["sha256"]:
                        raise ValueError("Backup checksum mismatch")
                    path.chmod(0o600)
                    progress(f"Verifying backup {index}/{len(files)}")
            database = directory / "library.sqlite"
            self._rewrite(database, directory, manifest["paths"], cache)
            check_cancel(cancel)
            # Safety snapshot is retained because applying restore never deletes old external assets.
            safety = self.root / "before-restore.sqlite"
            with (
                closing(sqlite3.connect(self.database)) as current,
                closing(sqlite3.connect(safety)) as target,
            ):
                current.backup(target)
            safety.chmod(0o600)
            marker = dict(directory=directory.name, digest=digest(database))
            temporary_marker = self.root / ".pending-restore.tmp"
            temporary_marker.write_text(json.dumps(marker))
            temporary_marker.replace(self.root / "pending-restore.json")
            prepared = True
            progress("Restore verified and prepared. Restart pidx to apply it.")
            return directory
        finally:
            if not prepared:
                shutil.rmtree(directory, ignore_errors=True)

    @staticmethod
    def _rewrite(database: Path, directory: Path, mapping: dict[str, str], cache: Path) -> None:
        """Remap verified asset paths in the staged database and validate catalog relationships."""
        from focal.database.migrate import REVISION

        with closing(sqlite3.connect(database)) as connection:
            if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Backup database failed integrity validation")
            revision = connection.execute("SELECT version_num FROM alembic_version").fetchone()[0]
            if revision not in {
                "0001_foundation",
                "0002_catalog_indexes",
                "0003_faces",
                "0004_semantic",
                "0005_library",
                "0006_browse",
                "0007_hidden_people",
                "0008_empty_trash",
                "0009_remove_ratings",
                "0010_face_cover_pose",
                "0011_media_documents",
                "0012_video_transcripts",
                "0013_photo_captions",
                REVISION,
            }:
                raise ValueError("Backup was created by an unsupported schema version")
            tables = {
                row[0]
                for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            for original, member in mapping.items():
                if (
                    not safe_member(member)
                    or not member.startswith("assets/")
                    or not (directory / member).is_file()
                ):
                    raise ValueError("Backup refers to a missing or unsafe asset")
                for table, column in ASSET_COLUMNS:
                    if table in tables:
                        connection.execute(
                            f"UPDATE {table} SET {column}=? WHERE {column}=?",
                            (str(directory / member), original),
                        )
            connection.execute(
                "UPDATE photos SET thumbnail=? || '/' || checksum || '.jpg'", (str(cache),)
            )
            if "settings" in tables:
                for key, text in list(
                    connection.execute(
                        "SELECT key,value FROM settings WHERE key IN ('faces','semantic','application')"
                    )
                ):
                    config = json.loads(text)
                    if key == "application":
                        config["cache_path"] = str(cache)
                    else:
                        fields = ("detector", "recognizer") if key == "faces" else ("checkpoint",)
                        for field in fields:
                            old = config.get(field, "")
                            if old in mapping:
                                config[field] = str(directory / mapping[old])
                        if any(not Path(config.get(field, "")).is_file() for field in fields):
                            config["enabled"] = False
                    connection.execute(
                        "UPDATE settings SET value=? WHERE key=?", (json.dumps(config), key)
                    )
            if "background_jobs" in tables:
                connection.execute(
                    "UPDATE background_jobs SET state='cancelled',message='Restored catalog; rerun explicitly' WHERE state IN ('queued','running')"
                )
            if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
                raise ValueError("Backup contains invalid catalog relationships")
            connection.commit()
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def apply_pending_restore(data: Path) -> bool:
    """Called before opening SQLite, while the application's catalog lock is held."""
    marker = data / "pending-restore.json"
    if not marker.exists():
        return False
    values = json.loads(marker.read_text())
    name = values["directory"]
    import re

    if not re.fullmatch(r"restore-[0-9a-f]{32}", name):
        raise ValueError("Invalid pending restore directory")
    directory = data / name
    if directory.is_symlink():
        raise ValueError("Unsafe pending restore directory")
    source = directory / "library.sqlite"
    database = data / "library.sqlite"
    if not source.exists() and database.exists() and digest(database) == values["digest"]:
        marker.unlink()
        return True
    if digest(source) != values["digest"]:
        raise ValueError("Pending restore checksum mismatch")
    if database.exists():
        with closing(sqlite3.connect(database)) as connection:
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    for suffix in ("-wal", "-shm"):
        Path(str(database) + suffix).unlink(missing_ok=True)
    source.replace(database)
    marker.unlink()
    return True
