"""Verify backup jobs behavior with synthetic local fixtures."""

from __future__ import annotations

import json
import sqlite3
import threading
import zipfile
from collections.abc import Callable
from concurrent.futures import CancelledError
from pathlib import Path
from typing import Any, NoReturn

import pytest
from sqlalchemy import select
from test_core import dataset
from test_faces import FakeProvider
from test_semantic import FakeCLIP, config

from focal.ai.faces import FaceService
from focal.ai.models import FaceConfig, save_config
from focal.ai.semantic_search import SemanticService
from focal.core.catalog_lock import acquire_catalog_lock
from focal.core.job_journal import JobJournal
from focal.core.jobs import CancellationToken
from focal.core.scanner import scan
from focal.database.store import BackgroundJob, Face, ImageEmbedding, Store
from focal.services.backup import BackupService, apply_pending_restore
from focal.services.library import LibraryService
from focal.services.tags import TagService


def catalog(tmp_path: Path) -> tuple[Store, Path, Path]:
    """Create a private temporary catalog with synthetic original photos."""
    root, data = tmp_path / "photos", tmp_path / "data"
    dataset(root)
    data.mkdir()
    store = Store(data / "library.sqlite")
    scan(store, root, tmp_path / "cache", threading.Event())
    return store, root, data


@pytest.mark.parametrize("revision", ["0008_empty_trash", "0011_media_documents"])
def test_backup_restore_remaps_assets_and_keeps_originals(tmp_path: Path, revision: str) -> None:
    """Restore catalog backups from supported prior revisions with their original assets."""

    # Arrange
    store, root, data = catalog(tmp_path)
    save_config(store, FaceConfig(minimum_faces=1))
    faces = FaceService(store)
    faces.index(FakeProvider(), threading.Event())
    faces.cluster(0.7, threading.Event())
    face = faces.faces(person_id=faces.people()[0].id)[0]
    faces.confirm([face.id])
    SemanticService(store, use_faiss=False).index(FakeCLIP(), config(), threading.Event())
    library = LibraryService(store)
    photo = store.page()[0]
    library.favorite([photo.id])
    library.assign_album([photo.id], library.create_album("Preserved"))
    TagService(store).add(photo.id, "Manual")
    with store.engine.begin() as connection:
        connection.exec_driver_sql(
            "ALTER TABLE photos ADD COLUMN rating INTEGER NOT NULL DEFAULT 0"
        )
        connection.exec_driver_sql("DROP TABLE video_speech_segments")
        connection.exec_driver_sql("DROP TABLE video_transcripts")
        connection.exec_driver_sql("UPDATE alembic_version SET version_num=?", (revision,))

    # Act
    library.trash([photo.id])
    before = {p: p.read_bytes() for p in root.iterdir()}
    destination = tmp_path / "backup.zip"
    service = BackupService(store)
    service.create(destination, threading.Event())

    # Assert
    assert destination.stat().st_mode & 0o077 == 0
    with zipfile.ZipFile(destination) as archive:
        assert "library.sqlite" in archive.namelist()
        assert any(name.startswith("assets/faces/") for name in archive.namelist())
        assert any(name.startswith("assets/semantic/") for name in archive.namelist())
        assert all(not name.startswith("photos/") for name in archive.namelist())
        assert all("indices" not in name for name in archive.namelist())

    # Arrange
    library.trash([photo.id], False)
    library.favorite([photo.id])

    # Act
    staged = service.prepare_restore(destination, tmp_path / "new-cache", threading.Event())

    # Assert
    assert store.count(favorites=True) == 0  # Staging never replaces a live DB.
    assert (data / "before-restore.sqlite").exists()

    # Arrange
    store.engine.dispose()

    # Act
    apply_pending_restore_result = apply_pending_restore(data)

    # Assert
    assert apply_pending_restore_result

    # Act
    apply_pending_restore_result_2 = apply_pending_restore(data)

    # Assert
    assert not apply_pending_restore_result_2

    # Arrange
    restored = Store(data / "library.sqlite")
    from focal.core.search import SearchFilters

    # Act
    photo = restored.page(filters=SearchFilters(in_trash=True))[0]

    # Assert
    assert photo.favorite

    # Act
    LibraryService(restored).trash([photo.id], False)

    # Assert
    assert restored.count(filters=SearchFilters(tags=("Manual",), album="Preserved")) == 1
    with restored.session() as session:
        current = session.get_one(Face, face.id)
        assert current.locked
        assert Path(current.embedding_path).is_relative_to(staged)
        assert Path(current.embedding_path).is_file()
        assert Path(current.thumbnail).is_file()
        embeddings = list(session.scalars(select(ImageEmbedding)))
        assert all(
            Path(item.path).is_relative_to(staged) and Path(item.path).exists()
            for item in embeddings
        )
    assert Path(photo.thumbnail).parent == tmp_path / "new-cache"
    assert all(path.read_bytes() == content for path, content in before.items())


def test_backup_cancellation_and_invalid_archive_preserve_live_catalog(tmp_path: Path) -> None:
    """Verify backup cancellation and invalid archive preserve live catalog."""

    # Arrange
    store, _, data = catalog(tmp_path)
    service = BackupService(store)
    destination = tmp_path / "backup.zip"
    destination.write_bytes(b"previous backup")
    cancel = threading.Event()

    # Act
    cancel.set()

    # Act / Assert
    with pytest.raises(CancelledError):
        service.create(destination, cancel)
    assert destination.read_bytes() == b"previous backup"

    # Arrange
    service.create(destination, threading.Event())
    with zipfile.ZipFile(destination) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    corrupt = tmp_path / "corrupt.zip"
    entries["library.sqlite"] = b"corrupted"

    # Act
    with zipfile.ZipFile(corrupt, "w") as archive:
        for name, value in entries.items():
            archive.writestr(name, value)

    # Act / Assert
    with pytest.raises(ValueError, match="checksum"):
        service.prepare_restore(corrupt, tmp_path / "cache", threading.Event())

    # Act
    with zipfile.ZipFile(corrupt, "a") as archive:
        archive.writestr("../escape", b"bad")

    # Act / Assert
    with pytest.raises(ValueError, match="Unsafe"):
        service.prepare_restore(corrupt, tmp_path / "cache", threading.Event())
    assert store.count() == 4
    assert not (data / "pending-restore.json").exists()
    assert not list(data.glob("restore-*"))

    # Act / Assert
    with pytest.raises(ValueError):
        service.create(Path(store.page()[0].path), threading.Event())


def test_backup_optional_models_and_interrupted_apply(tmp_path: Path) -> None:
    """Verify backup optional models and interrupted apply."""

    # Arrange
    store, _, data = catalog(tmp_path)
    detector, recognizer = tmp_path / "detector.onnx", tmp_path / "recognizer.onnx"
    detector.write_bytes(b"synthetic detector")
    recognizer.write_bytes(b"synthetic recognizer")
    save_config(store, FaceConfig(detector=str(detector), recognizer=str(recognizer)))
    service = BackupService(store)
    destination = tmp_path / "models.zip"
    service.create(destination, threading.Event(), include_models=True)

    # Act
    staged = service.prepare_restore(destination, tmp_path / "cache", threading.Event())

    # Assert
    with sqlite3.connect(staged / "library.sqlite") as connection:
        cfg = json.loads(
            connection.execute("SELECT value FROM settings WHERE key='faces'").fetchone()[0]
        )
        assert Path(cfg["detector"]).read_bytes() == b"synthetic detector"
        assert Path(cfg["recognizer"]).read_bytes() == b"synthetic recognizer"
    # Simulate a kill immediately after replacing DB, before removing the marker.
    # Arrange
    store.engine.dispose()
    with sqlite3.connect(data / "library.sqlite") as connection:
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    (staged / "library.sqlite").replace(data / "library.sqlite")

    # Act
    apply_pending_restore_result = apply_pending_restore(data)

    # Assert
    assert apply_pending_restore_result
    assert not (data / "pending-restore.json").exists()


def test_job_journal_recovery_cancellation_failure_and_retry(tmp_path: Path) -> None:
    """Verify job journal recovery cancellation failure and retry."""

    # Arrange
    store, _, _ = catalog(tmp_path)
    journal = JobJournal(store)

    # Act
    job_id = journal.enqueue("scan", "/photos", {})

    # Assert
    assert journal.enqueue("scan", "/photos", {}) == job_id

    # Arrange
    journal.update(job_id, state="running")

    # Act
    recover_result = journal.recover()

    # Assert
    assert recover_result[0].state == "queued"

    # Arrange
    token = CancellationToken()
    token.resume_on_restart = True

    def stop(report: Callable[[str], None]) -> Any:
        """Report synthetic progress and request a resumable shutdown interruption."""
        report("Synthetic progress")
        token.set()
        return 1, 0

    # Act
    run_result = journal.run(job_id, token, stop, lambda _: None)

    # Assert
    assert run_result == (1, 0)
    assert journal.history()[0].state == "queued"

    # Act
    token = CancellationToken()

    def fail(report: Callable[[str], None]) -> NoReturn:
        """Raise a deterministic operation error for failure and recovery assertions."""
        raise ValueError("synthetic failure")

    # Act / Assert
    with pytest.raises(ValueError):
        journal.run(job_id, token, fail, lambda _: None)
    assert journal.history()[0].state == "failed"

    # Act
    retry_result = journal.retry(job_id)

    # Assert
    assert retry_result.state == "queued"

    # Act
    journal.run(job_id, token, lambda _: (1, 2), lambda _: None)

    # Assert
    assert journal.history()[0].state == "failed"  # Per-file errors must remain retryable.

    # Arrange
    journal.retry(job_id)

    # Act
    journal.run(job_id, token, lambda _: (4, 0), lambda _: None)

    # Assert
    assert journal.history()[0].state == "complete"
    with store.session() as session:
        assert session.get_one(BackgroundJob, job_id).attempts == 4

    # Act / Assert
    with pytest.raises(ValueError):
        journal.enqueue("download", "model", {})

    # Arrange
    token = CancellationToken()

    def cancel(report: Callable[[str], None]) -> NoReturn:
        """Request cancellation after the current non-interruptible operation."""
        token.set()
        raise CancelledError()

    # Act
    second = journal.enqueue("duplicates", "library", {})

    # Act / Assert
    with pytest.raises(CancelledError):
        journal.run(second, token, cancel, lambda _: None)
    assert journal.history()[0].state == "cancelled"


def test_catalog_process_lock_prevents_simultaneous_writers(tmp_path: Path) -> None:
    """Verify catalog process lock prevents simultaneous writers."""

    # Arrange
    # Act / Assert
    first = acquire_catalog_lock(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="already open"):
            acquire_catalog_lock(tmp_path)
    finally:
        first.close()
    acquire_catalog_lock(tmp_path).close()


def test_archive_aliases_and_size_limits_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify archive aliases and size limits are rejected."""

    # Arrange
    import focal.services.backup as backup

    # Act / Assert
    # Assert
    assert not backup.safe_member("assets/./alias")
    assert not backup.safe_member("assets//alias")
    assert not backup.safe_member(".")

    # Arrange
    store, _, data = catalog(tmp_path)
    service = BackupService(store)
    destination = tmp_path / "backup.zip"
    service.create(destination, threading.Event())

    # Act
    monkeypatch.setattr(backup, "MAX_BACKUP_BYTES", 100)

    # Act / Assert
    with pytest.raises(ValueError, match="limit"):
        service.create(tmp_path / "too-large.zip", threading.Event())

    # Act / Assert
    with pytest.raises(ValueError, match="limit"):
        service.prepare_restore(destination, tmp_path / "cache", threading.Event())
    assert not (data / "pending-restore.json").exists()
    assert store.count() == 4
