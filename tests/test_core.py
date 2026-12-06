"""Verify core behavior with synthetic local fixtures."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
from PIL import Image
from sqlalchemy import select

from focal.core.scanner import ScanProgress, scan
from focal.database.store import Person, Photo, Store


def dataset(root: Path, count: int = 4) -> None:
    """Create synthetic camera photos with deterministic capture metadata and pixel colors."""
    root.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        exif = Image.Exif()
        exif[36867] = "2024:04:12 10:20:30"
        Image.new("RGB", (80 + index, 60), (index * 30, 80, 120)).save(
            root / f"image-{index}.jpg", exif=exif
        )


def test_scan_incremental_metadata_and_missing(tmp_path: Path) -> None:
    """Verify scan incremental metadata and missing."""

    # Arrange
    root, cache = tmp_path / "photos", tmp_path / "cache"
    dataset(root)
    store = Store(tmp_path / "library.sqlite")

    # Act
    scan_result = scan(store, root, cache, threading.Event())

    # Assert
    assert scan_result == (4, 0)

    # Act
    photos = store.page()

    # Assert
    assert len(photos) == 4
    assert photos[0].capture == "2024:04:12 10:20:30"
    assert "DateTimeOriginal" in json.loads(photos[0].metadata_json)
    assert all(Path(p.thumbnail).exists() for p in photos)

    # Act
    scan_result_2 = scan(store, root, cache, threading.Event())

    # Assert
    assert scan_result_2 == (0, 0)

    # Arrange
    original = root / "image-0.jpg"
    Image.new("RGB", (200, 120)).save(original)

    # Act
    scan_result_3 = scan(store, root, cache, threading.Event())

    # Assert
    assert scan_result_3 == (1, 0)

    # Arrange
    original.unlink()

    # Act
    scan(store, root, cache, threading.Event())

    # Assert
    assert len(store.page()) == 3
    with store.session() as session:
        assert len(list(session.scalars(select(Photo)))) == 4

    # Arrange
    dataset(root)

    # Act
    scan(store, root, cache, threading.Event())

    # Assert
    assert len(store.page()) == 4


def test_filters_favorites_paging_and_migration(tmp_path: Path) -> None:
    """Verify filters favorites paging and migration."""

    # Arrange
    root = tmp_path / "photos"
    dataset(root)
    store = Store(tmp_path / "library.sqlite")
    scan(store, root, tmp_path / "cache", threading.Event())
    photo = store.page(query="image-1")[0]

    # Act
    favorite_result = store.favorite(photo.id)

    # Assert
    assert favorite_result
    assert [p.id for p in store.page(favorites=True)] == [photo.id]
    assert len(store.page(limit=2)) == 2
    assert not ({p.id for p in store.page(limit=2)} & {p.id for p in store.page(offset=2, limit=2)})
    assert not store.page(query="%")

    # Arrange
    store.engine.dispose()

    # Act
    reopened = Store(tmp_path / "library.sqlite")

    # Assert
    assert reopened.page(favorites=True)[0].id == photo.id


def test_cancel_and_restart_preserves_catalog(tmp_path: Path) -> None:
    """Verify cancel and restart preserves catalog."""

    # Arrange
    root, cache = tmp_path / "photos", tmp_path / "cache"
    dataset(root)
    store = Store(tmp_path / "library.sqlite")
    cancel = threading.Event()

    def progress(message: str) -> None:
        """Observe worker progress and apply the test cancellation trigger."""
        cancel.set()

    # Act
    scan_result = scan(store, root, cache, cancel, progress)

    # Assert
    assert scan_result[0] == 1

    # Arrange
    cancel.clear()

    # Act
    scan_result_2 = scan(store, root, cache, cancel)

    # Assert
    assert scan_result_2 == (3, 0)
    assert len(store.page()) == 4


def test_corrupt_file_does_not_abort_and_cache_regenerates(tmp_path: Path) -> None:
    """Verify corrupt file does not abort and cache regenerates."""

    # Arrange
    root, cache = tmp_path / "photos", tmp_path / "cache"
    dataset(root, 1)
    (root / "broken.jpg").write_bytes(b"not an image")
    store = Store(tmp_path / "library.sqlite")

    # Act
    scan_result = scan(store, root, cache, threading.Event())

    # Assert
    assert scan_result == (1, 1)

    # Arrange
    Path(store.page()[0].thumbnail).unlink()

    # Act
    scan_result_2 = scan(store, root, cache, threading.Event())

    # Assert
    assert scan_result_2 == (1, 1)


def test_sources_unchanged(tmp_path: Path) -> None:
    """Verify scanning preserves the bytes of the original photo."""

    # Arrange
    root = tmp_path / "photos"
    dataset(root, 1)
    photo = root / "image-0.jpg"
    before = photo.read_bytes()
    store = Store(tmp_path / "db")

    # Act
    scan(store, root, tmp_path / "cache", threading.Event())

    # Assert
    assert photo.read_bytes() == before


def test_scan_progress_includes_unchanged_and_corrupt_files(tmp_path: Path) -> None:
    """Verify scan progress includes unchanged and corrupt files."""

    # Arrange
    root = tmp_path / "photos"
    dataset(root, 3)
    store = Store(tmp_path / "db")
    events: list[ScanProgress] = []
    cache = tmp_path / "cache"
    scan(store, root, cache, threading.Event())
    (root / "bad.png").write_bytes(b"bad")

    # Act
    scan_result = scan(store, root, cache, threading.Event(), report=events.append)

    # Assert
    assert scan_result == (0, 1)
    assert events[0].phase == "Discovering"
    assert events[-1].completed == events[-1].total == 4
    assert events[-1].indexed == 0
    assert events[-1].errors == 1


def test_cancel_during_discovery_does_not_hide_existing_photos(tmp_path: Path) -> None:
    """Verify cancel during discovery does not hide existing photos."""

    # Arrange
    root = tmp_path / "photos"
    dataset(root, 3)
    store = Store(tmp_path / "db")
    cache = tmp_path / "cache"
    scan(store, root, cache, threading.Event())
    cancel = threading.Event()

    def report(event: ScanProgress) -> None:
        """Publish progress without changing the operation outcome."""
        cancel.set()

    # Act
    scan_result = scan(store, root, cache, cancel, report=report)

    # Assert
    assert scan_result == (0, 0)
    assert store.count() == 3

    # Act
    scan_result_2 = scan(store, root, cache, threading.Event())

    # Assert
    assert scan_result_2 == (0, 0)


@pytest.mark.parametrize(
    ("extension", "width", "height"), [("jpg", 120, 80), ("jpg", 4033, 3025), ("tiff", 120, 80)]
)
def test_orientation_and_capture_date_fallback(
    tmp_path: Path, extension: str, width: int, height: int
) -> None:
    """Verify orientation and capture date fallback."""

    # Arrange
    from focal.core.scanner import inspect_image

    root = tmp_path / "photos"
    root.mkdir()
    cache = tmp_path / "cache"
    cache.mkdir()
    exif = Image.Exif()
    exif[274] = 6
    photo = root / f"rotated.{extension}"
    Image.new("RGB", (width, height)).save(photo, exif=exif)

    # Act
    values = inspect_image(photo, cache)

    # Assert
    assert (values["width"], values["height"]) == (height, width)
    assert values["capture"]
    assert "File modification time" in json.loads(values["metadata_json"])["CaptureDateSource"]
    with Image.open(values["thumbnail"]) as thumbnail:
        assert thumbnail.width < thumbnail.height <= 512


def test_interrupted_scan_can_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify interrupted scan can resume."""

    # Arrange
    import pytest

    import focal.core.scanner as scanner

    root = tmp_path / "photos"
    dataset(root, 3)
    store = Store(tmp_path / "db")
    original = scanner.inspect_image
    calls = 0

    def interrupted(path: Path, cache: Path) -> dict:
        """Interrupt image inspection to exercise restart-safe scanner recovery."""
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated process interruption")
        return original(path, cache)

    # Act
    monkeypatch.setattr(scanner, "inspect_image", interrupted)

    # Act / Assert
    with pytest.raises(RuntimeError, match="simulated"):
        scan(store, root, tmp_path / "cache", threading.Event())
    assert store.count() == 1

    # Arrange
    monkeypatch.setattr(scanner, "inspect_image", original)

    # Act
    scan_result = scan(store, root, tmp_path / "cache", threading.Event())

    # Assert
    assert scan_result == (2, 0)
    assert store.count() == 3


def test_older_catalog_migrates_without_data_loss(tmp_path: Path) -> None:
    """Verify older catalog migrates without data loss."""

    # Arrange
    from focal.database.migrate import REVISION

    root = tmp_path / "photos"
    dataset(root, 1)
    store = Store(tmp_path / "db")
    scan(store, root, tmp_path / "cache", threading.Event())
    photo_id = store.page()[0].id

    # Act
    store.favorite(photo_id)
    with store.engine.begin() as connection:
        connection.exec_driver_sql("DROP INDEX ix_photos_browse_capture")
        connection.exec_driver_sql("UPDATE alembic_version SET version_num='0001_foundation'")
    store.engine.dispose()
    reopened = Store(tmp_path / "db")

    # Assert
    assert reopened.page(favorites=True)[0].id == photo_id
    with reopened.engine.connect() as connection:
        assert (
            connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar()
            == REVISION
        )
        assert connection.exec_driver_sql(
            "SELECT name FROM sqlite_master WHERE name='ix_photos_browse_capture'"
        ).scalar()


def test_ai_photo_order_uses_capture_across_pages(tmp_path: Path) -> None:
    """Return visible photos from newest capture to oldest through page boundaries and ties."""
    # Arrange
    root = tmp_path / "photos"
    dataset(root, 105)
    store = Store(tmp_path / "catalog.sqlite")
    scan(store, root, tmp_path / "cache", threading.Event())
    with store.session.begin() as session:
        photos = list(session.scalars(select(Photo).order_by(Photo.id)))
        photos[0].capture = "2023:01:01 00:00:00"
        photos[-1].capture = "2025:01:01 00:00:00"
        photos[1].missing = True
        photos[2].trashed = True
    expected = [photos[-1].id, *(photo.id for photo in photos[3:-1]), photos[0].id]

    # Act
    total, index_order = store.photos_for_ai()
    ordered_ids = [photo.id for photo in index_order]

    # Assert
    assert total == 103
    assert ordered_ids == expected


def test_hidden_people_migration_keeps_existing_identities_visible(tmp_path: Path) -> None:
    """Upgrade a pre-hide catalog without changing a named person's identity."""
    # Arrange
    path = tmp_path / "catalog.sqlite"
    store = Store(path)
    with store.session.begin() as session:
        person = Person(name="Alice")
        session.add(person)
        session.flush()
        person_id = person.id
    with store.engine.begin() as connection:
        connection.exec_driver_sql("ALTER TABLE people DROP COLUMN hidden")
        connection.exec_driver_sql("UPDATE alembic_version SET version_num='0006_browse'")

    # Act
    upgraded = Store(path)
    with upgraded.session() as session:
        current = session.get_one(Person, person_id)

    # Assert
    assert current.id == person_id
    assert current.name == "Alice"
    assert not current.hidden
