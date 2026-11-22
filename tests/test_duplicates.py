"""Verify duplicates behavior with synthetic local fixtures."""

from __future__ import annotations

import json
import random
import shutil
import threading
from concurrent.futures import CancelledError
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from sqlalchemy import select

from focal.core.scanner import scan
from focal.database.store import PerceptualHash, Photo, Setting, SimilarityRun, Store
from focal.services.duplicates import DuplicateService, HashTree, dhash
from focal.services.library import LibraryService


def patterned(root: Path) -> None:
    """Create deterministic image variants for exact and perceptual duplicate review."""
    root.mkdir()
    image = Image.new("RGB", (240, 160), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 40, 100, 120), fill="blue")
    draw.ellipse((120, 20, 200, 100), fill="red")
    image.save(root / "first.jpg", quality=95)
    shutil.copyfile(root / "first.jpg", root / "exact.jpg")
    image.resize((480, 320)).save(root / "resized.jpg", quality=85)
    inverted = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    inverted.save(root / "different.jpg")


def test_exact_and_perceptual_duplicates_are_reviewable_and_non_destructive(tmp_path: Path) -> None:
    """Verify exact and perceptual duplicates are reviewable and non destructive."""

    # Arrange
    root, cache = tmp_path / "photos", tmp_path / "cache"
    patterned(root)
    store = Store(tmp_path / "library.sqlite")

    # Act
    scan(store, root, cache, threading.Event())
    service = DuplicateService(store)
    originals = {p: p.read_bytes() for p in root.iterdir()}
    exact = service.exact()

    # Assert
    assert len(exact) == 1 and exact[0].count == 2
    assert len(store.page(filters=exact[0].filters)) == 2

    # Act
    index_result = service.index(5, threading.Event())

    # Assert
    assert index_result == (4, 0)

    # Act
    groups = service.similar()

    # Assert
    assert len(groups) == 1 and groups[0].count == 3

    # Act
    members = store.page(filters=groups[0].filters)

    # Assert
    assert {p.filename for p in members} == {"first.jpg", "exact.jpg", "resized.jpg"}
    # Cached fingerprints avoid decoding again, including after cache eviction.
    # Arrange
    for photo in store.page():
        Path(photo.thumbnail).unlink(missing_ok=True)

    # Act
    index_result_2 = service.index(5, threading.Event())

    # Assert
    assert index_result_2 == (4, 0)
    assert len(service.similar()) == 1

    # Act
    LibraryService(store).trash([members[-1].id])

    # Assert
    assert service.similar()[0].count == 2
    # A changed group representative must not leave misleading groups behind.
    # Arrange
    leader = int(groups[0].key)

    # Act
    with store.session.begin() as session:
        session.get_one(Photo, leader).checksum = "changed"

    # Assert
    assert service.similar() == []
    assert store.page(filters=groups[0].filters) == []
    assert all(path.read_bytes() == content for path, content in originals.items())


def test_cancelled_similarity_keeps_previous_generation(tmp_path: Path) -> None:
    """Verify cancelled similarity keeps previous generation."""

    # Arrange
    root = tmp_path / "photos"
    patterned(root)
    store = Store(tmp_path / "library.sqlite")
    scan(store, root, tmp_path / "cache", threading.Event())
    service = DuplicateService(store)

    # Act
    service.index(5, threading.Event())
    with store.session() as session:
        previous = session.get_one(Setting, "similarity_run").value
    cancel = threading.Event()

    # Act / Assert
    with pytest.raises(CancelledError):
        service.index(5, cancel, lambda _: cancel.set())
    with store.session() as session:
        assert session.get_one(Setting, "similarity_run").value == previous
        assert list(session.scalars(select(SimilarityRun.id))) == [json.loads(previous)]
        assert len(list(session.scalars(select(PerceptualHash)))) == 4
    assert service.similar()[0].count == 3


def test_bk_nearest_matches_exhaustive_search() -> None:
    """Verify bk nearest matches exhaustive search."""

    # Arrange
    rng = random.Random(42)
    tree, values = HashTree(), []

    # Act
    for pid in range(100):
        value = rng.getrandbits(64)
        tree.add(value, pid)
        values.append((value, pid))

    # Assert
    for value, _ in values:
        query = value ^ rng.getrandbits(8)
        radius = 5
        expected = sorted(
            ((query ^ stored).bit_count(), pid)
            for stored, pid in values
            if (query ^ stored).bit_count() <= radius
        )
        assert tree.nearest(query, radius) == (expected[0] if expected else None)

    # Arrange
    image = Image.new("RGB", (100, 60), "white")

    # Act
    observed_dhash_1 = dhash(image)

    # Assert
    assert observed_dhash_1 == 0
