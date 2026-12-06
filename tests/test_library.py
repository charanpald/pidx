"""Verify library behavior with synthetic local fixtures."""

from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image
from PySide6 import QtWidgets
from sqlalchemy import select
from test_core import dataset
from test_faces import FakeProvider
from test_semantic import FakeCLIP, config

from focal.ai.faces import FaceService
from focal.ai.models import FaceConfig, save_config
from focal.ai.semantic_search import SemanticService
from focal.core.cache import ThumbnailCache
from focal.core.metadata import gps_coordinates
from focal.core.scanner import scan
from focal.core.search import SearchFilters
from focal.core.settings import AppConfig, load_app_config, save_app_config
from focal.core.thumbnails import ensure_cache, load_thumbnail
from focal.database.store import Face, Photo, Store
from focal.services.library import LibraryService
from focal.services.places import PlacesService
from focal.services.tags import TagService


@pytest.fixture
def library(tmp_path: Path) -> tuple[Store, LibraryService, Path, Path]:
    """Prepare synthetic catalog records and injected local services for a test."""
    root, cache = tmp_path / "photos", tmp_path / "cache"
    dataset(root)
    store = Store(tmp_path / "library.sqlite")
    scan(store, root, cache, threading.Event())
    return store, LibraryService(store), root, cache


def test_albums_rating_timeline_trash_are_non_destructive(
    library: tuple[Store, LibraryService, Path, Path],
) -> None:
    """Verify albums rating timeline trash are non destructive."""

    # Arrange
    store, service, root, _ = library
    before = {p: p.read_bytes() for p in root.iterdir()}
    ids = [p.id for p in store.page()]
    album = service.create_album("Holiday")

    # Act
    create_album_result = service.create_album("holiday")

    # Assert
    assert create_album_result == album

    # Arrange
    service.assign_album(ids[:3], album)

    # Act
    service.assign_album(ids[:3], album)

    # Assert
    assert service.albums()[0].count == 3

    # Act
    service.rename_album(album, "Summer")

    # Assert
    assert store.count(filters=SearchFilters(album="summer")) == 3

    # Arrange
    service.rating(ids[:2], 5)

    # Act
    service.rating(ids[2:], 2)

    # Assert
    assert store.count(filters=SearchFilters(minimum_rating=4)) == 2
    assert [p.rating for p in store.page(sort="rating")] == [5, 5, 2, 2]

    # Act / Assert
    with pytest.raises(ValueError):
        service.rating(ids, 6)
    assert service.timeline("Year")[0].title == "2024"
    assert service.timeline("Day")[0].title == "2024-04-12"

    # Arrange
    service.favorite(ids[:1])
    TagService(store).add(ids[0], "Keep")

    # Act
    service.trash(ids[:1])

    # Assert
    assert store.count() == 3
    assert store.count(favorites=True) == 0
    assert service.albums()[0].count == 2
    assert service.timeline()[0].count == 3
    assert store.count(filters=SearchFilters(in_trash=True)) == 1

    # Act
    scan(store, root, library[3], threading.Event())

    # Assert
    assert store.count() == 3  # Rescanning must not undo Trash.

    # Act
    service.trash(ids[:1], False)

    # Assert
    assert store.count(favorites=True, filters=SearchFilters(tags=("Keep",), minimum_rating=5)) == 1
    assert service.albums()[0].count == 3

    # Act
    service.assign_album(ids[:1], album, False)

    # Assert
    assert service.albums()[0].count == 2

    # Act
    service.delete_album(album)

    # Assert
    assert service.albums() == []
    assert all(path.read_bytes() == content for path, content in before.items())


def test_trash_hides_faces_semantic_and_places_but_restores_corrections(
    library: tuple[Store, LibraryService, Path, Path],
) -> None:
    """Verify trash hides faces semantic and places but restores corrections."""

    # Arrange
    store, service, _, _ = library
    save_config(store, FaceConfig(minimum_faces=1))
    faces, semantic = FaceService(store), SemanticService(store, use_faiss=False)
    faces.index(FakeProvider(), threading.Event())
    faces.cluster(0.7, threading.Event())
    alice = faces.people()[0]
    faces.rename(alice.id, "Alice")
    face = faces.faces(person_id=alice.id)[0]
    faces.confirm([face.id])

    # Act
    semantic.index(FakeCLIP(), config(), threading.Event())
    with store.session.begin() as session:
        photo = session.get_one(Photo, face.photo_id)
        photo.latitude, photo.longitude = 51.5, -0.1

    # Assert
    assert PlacesService(store).groups()[0].count == 1

    # Arrange
    before = store.count(person_id=alice.id)

    # Act
    service.trash([face.photo_id])

    # Assert
    assert store.count(person_id=alice.id) == before - 1
    assert not faces.faces(photo_id=face.photo_id)
    assert len(semantic.search(FakeCLIP(), "beach", SearchFilters(), threading.Event())) == 3
    assert not PlacesService(store).groups()

    # Act
    service.trash([face.photo_id], False)

    # Assert
    assert store.count(person_id=alice.id) == before
    assert faces.faces(photo_id=face.photo_id)[0].locked
    assert len(semantic.search(FakeCLIP(), "beach", SearchFilters(), threading.Event())) == 4


def test_missing_trashed_photos_remain_recoverable(
    library: tuple[Store, LibraryService, Path, Path],
) -> None:
    """Verify missing trashed photos remain recoverable."""

    # Arrange
    store, service, root, cache = library
    photo = store.page()[0]
    service.trash([photo.id])
    Path(photo.path).unlink()

    # Act
    scan(store, root, cache, threading.Event())

    # Assert
    assert store.page(filters=SearchFilters(in_trash=True))[0].missing

    # Act
    service.trash([photo.id], False)

    # Assert
    assert store.count() == 3

    # Arrange
    dataset(root)

    # Act
    scan(store, root, cache, threading.Event())

    # Assert
    assert store.count() == 4


def test_move_within_root_keeps_identity_organization_and_face_corrections(
    library: tuple[Store, LibraryService, Path, Path],
) -> None:
    """Verify move within root keeps identity organization and face corrections."""

    # Arrange
    store, service, root, cache = library
    save_config(store, FaceConfig(minimum_faces=1))
    faces = FaceService(store)
    faces.index(FakeProvider(), threading.Event())
    faces.cluster(0.7, threading.Event())
    photo = store.page(query="image-0")[0]
    face = faces.faces(photo_id=photo.id)[0]
    faces.confirm([face.id])
    service.favorite([photo.id])
    service.rating([photo.id], 4)
    album = service.create_album("Moves")
    service.assign_album([photo.id], album)
    TagService(store).add(photo.id, "Manual")
    destination = root / "nested" / "renamed.jpg"
    destination.parent.mkdir()
    Path(photo.path).rename(destination)

    # Act
    scan_result = scan(store, root, cache, threading.Event())

    # Assert
    assert scan_result == (1, 0)

    # Act
    current = store.page(query="renamed")[0]

    # Assert
    assert (current.id, current.favorite, current.rating) == (photo.id, True, 4)
    assert store.count(filters=SearchFilters(album="Moves", tags=("Manual",))) == 1
    with store.session() as session:
        assert session.get_one(Face, face.id).locked

    # Act
    index_result = faces.index(FakeProvider(), threading.Event())

    # Assert
    assert index_result == (0, 0)


def test_cache_evicts_only_managed_thumbnails_and_regenerates(
    library: tuple[Store, LibraryService, Path, Path], qapp: QtWidgets.QApplication
) -> None:
    """Verify cache evicts only managed thumbnails and regenerates."""

    # Arrange
    store, _, root, cache = library
    before = {p: p.read_bytes() for p in root.iterdir()}
    photo = store.page()[0]
    unusual = cache / "keep.txt"
    unusual.write_text("not a thumbnail")

    # Act
    trim_result = ThumbnailCache(store, cache).trim(0)

    # Assert
    assert trim_result[0] == 4
    assert unusual.exists()
    assert not Path(photo.thumbnail).exists()

    # Act
    load_thumbnail_result = load_thumbnail(photo)

    # Assert
    assert not load_thumbnail_result.isNull()
    assert Path(photo.thumbnail).exists()
    assert all(path.read_bytes() == content for path, content in before.items())

    # Act / Assert
    with pytest.raises(ValueError):
        ensure_cache(root)

    # Act
    trim_result_2 = ThumbnailCache(store, root).trim(0)

    # Assert
    assert trim_result_2 == (0, 0)
    # Even a SHA-named catalog original inside an explicitly managed cache is protected.
    # Arrange
    source = cache / ("a" * 64 + ".jpg")
    Image.new("RGB", (5, 5)).save(source)
    with store.session.begin() as session:
        current = session.get_one(Photo, photo.id)
        current.path = str(source)

    # Act
    ThumbnailCache(store, cache).trim(0)

    # Assert
    assert source.exists()


def test_scanner_skips_managed_cache_and_data_inside_library(tmp_path: Path) -> None:
    """Verify scanner skips managed cache and data inside library."""

    # Arrange
    root = tmp_path / "library"
    dataset(root, 1)
    data, cache = root / ".focal", root / ".thumbnails"
    data.mkdir()
    store = Store(data / "library.sqlite")
    ensure_cache(cache)
    Image.new("RGB", (2, 2)).save(cache / ("a" * 64 + ".jpg"))
    Image.new("RGB", (2, 2)).save(data / "face.jpg")

    # Act
    scan_result = scan(store, root, cache, threading.Event())

    # Assert
    assert scan_result == (1, 0)
    assert store.count() == 1

    # Act / Assert
    with pytest.raises(ValueError):
        scan(store, cache, cache, threading.Event())


def test_gps_coordinates_and_place_filter(
    library: tuple[Store, LibraryService, Path, Path],
) -> None:
    """Verify GPS coordinates and locality filtering."""

    # Arrange
    store, _, _, _ = library

    # Act
    observed_gps_coordinates_1 = gps_coordinates(
        {1: "S", 2: (33, 30, 0), 3: "W", 4: (70, 15, 0)}, {}
    )

    # Assert
    assert observed_gps_coordinates_1 == (-33.5, -70.25)

    # Act
    observed_gps_coordinates_2 = gps_coordinates({}, {"GPSLatitude": "51.5", "GPSLongitude": "-.1"})

    # Assert
    assert observed_gps_coordinates_2 == (51.5, -0.1)
    for invalid in ("nan", "inf", "91"):
        assert gps_coordinates({}, {"GPSLatitude": invalid, "GPSLongitude": "0"}) == (None, None)

    # Act
    observed_gps_coordinates_3 = gps_coordinates({2: (1,), 4: (1, 0, 0)}, {})

    # Assert
    assert observed_gps_coordinates_3 == (None, None)

    # Arrange
    with store.session.begin() as session:
        photos = list(session.scalars(select(Photo).order_by(Photo.id)))
        for photo, (lat, lon) in zip(
            photos,
            [(51.54057, -0.14334), (51.51279, -0.09184), (-30.0, 179.0), (-30.0, -179.0)],
            strict=True,
        ):
            photo.latitude, photo.longitude = lat, lon

    # Act
    groups = PlacesService(store).groups()
    london = store.page(filters=SearchFilters(place_id=2643743))
    outlying = store.count(filters=SearchFilters(place_id=0))
    across_dateline = store.count(filters=SearchFilters(geo_bounds=(-31, 178, -29, -178)))

    # Assert
    assert [(group.name, group.country, group.count) for group in groups] == [
        ("London, England", "GB", 2),
        ("Outlying locations", "", 2),
    ]
    assert {photo.id for photo in london} == {photo.id for photo in photos[:2]}
    assert outlying == across_dateline == 2


def test_application_settings_validate_and_persist(
    library: tuple[Store, LibraryService, Path, Path], tmp_path: Path
) -> None:
    """Verify application settings validate and persist."""

    # Arrange
    store, _, root, _ = library

    # Act
    observed_load_app_config_1 = load_app_config(store)

    # Assert
    assert observed_load_app_config_1 == AppConfig()

    # Arrange
    cfg = AppConfig(
        monitoring=False, workers=2, cache_path=str(tmp_path / "custom-cache"), cache_mb=24
    )
    save_app_config(store, cfg)

    # Act
    observed_load_app_config_2 = load_app_config(store)

    # Assert
    assert observed_load_app_config_2 == cfg

    # Act / Assert
    with pytest.raises(ValueError):
        save_app_config(store, replace(cfg, workers=0))

    # Act / Assert
    with pytest.raises(ValueError):
        save_app_config(store, replace(cfg, cache_path=str(root)))


def test_phase_three_schema_upgrade_preserves_catalog(tmp_path: Path) -> None:
    """Verify phase three schema upgrade preserves catalog."""

    # Arrange
    store = Store(tmp_path / "library.sqlite")
    with store.engine.begin() as connection:
        connection.exec_driver_sql("DROP INDEX ix_photos_visibility_capture")
        connection.exec_driver_sql("DROP INDEX ix_photos_release_rating")
        for table in ("similar_members", "similarity_runs", "perceptual_hashes", "background_jobs"):
            connection.exec_driver_sql(f"DROP TABLE {table}")
        for column in ("trashed", "rating", "latitude", "longitude", "metadata_version"):
            connection.exec_driver_sql(f"ALTER TABLE photos DROP COLUMN {column}")
        connection.exec_driver_sql(
            "INSERT INTO photos (id,path,folder,filename,size,mtime_ns,width,height,checksum,capture,metadata_json,thumbnail,imported,favorite,missing) VALUES (1,'/original.jpg','/','original.jpg',10,20,30,40,'abc','2024:01:01 00:00:00','{}','/cache','2024-01-01 00:00:00',1,0)"
        )
        connection.exec_driver_sql("UPDATE alembic_version SET version_num='0004_semantic'")
    store.engine.dispose()
    reopened = Store(tmp_path / "library.sqlite")

    # Act
    photo = reopened.page()[0]

    # Assert
    assert photo.id == 1 and photo.favorite and photo.rating == 0 and not photo.trashed
    assert photo.latitude is None and photo.metadata_version == 0
    assert LibraryService(reopened).timeline()[0].count == 1
