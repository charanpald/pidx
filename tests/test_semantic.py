"""Verify semantic behavior with synthetic local fixtures."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import NoReturn

import pytest
from PIL import Image
from sqlalchemy import select
from test_core import dataset

from focal.ai.embeddings import SemanticConfig, load_semantic_config, save_semantic_config
from focal.ai.faces import FaceService
from focal.ai.semantic_search import SemanticService
from focal.ai.vector_index import VectorRecord
from focal.core.scanner import scan
from focal.core.search import SearchFilters
from focal.database.store import ImageEmbedding, Photo, Store
from focal.services.tags import TagService


class FakeCLIP:
    """Encode synthetic images and concepts into deterministic normalized test spaces."""

    model_id = "synthetic-clip-v1"

    def __init__(self) -> None:
        """Start the synthetic paired encoder with empty image and query call histories."""
        self.images = 0
        self.queries: list[str] = []

    def encode_image(self, image: Image.Image) -> tuple[float, ...]:
        """Encode the synthetic image into a deterministic test embedding."""
        self.images += 1
        pixel = image.getpixel((0, 0))
        assert isinstance(pixel, tuple), "Synthetic provider expects an RGB image"
        return (3.0, 0.0, 0.0) if pixel[0] < 45 else (0.0, 4.0, 0.0)

    def encode_text(self, texts: list[str]) -> list[tuple[float, ...]]:
        """Encode the supplied concepts into deterministic test embeddings."""
        self.queries.extend(texts)
        return [
            (
                (2.0, 0.0, 0.0)
                if "beach" in text.lower()
                else (0.0, 2.0, 0.0) if "mountain" in text.lower() else (0.0, 0.0, 1.0)
            )
            for text in texts
        ]


@pytest.fixture
def semantic_library(tmp_path: Path) -> tuple[Store, SemanticService, Path]:
    """Prepare a synthetic photo catalog and a local semantic-search service."""
    root = tmp_path / "photos"
    dataset(root)
    store = Store(tmp_path / "db")
    scan(store, root, tmp_path / "cache", threading.Event())
    return store, SemanticService(store), root


def config() -> SemanticConfig:
    """Return semantic settings suitable for deterministic provider tests."""
    return SemanticConfig(vocabulary=("Beach", "Mountain"), tag_threshold=0.5)


@pytest.mark.parametrize("use_faiss", [True, False])
def test_index_normalized_persistent_search_and_offline_reopen(
    semantic_library: tuple[Store, SemanticService, Path], use_faiss: bool
) -> None:
    """Verify index normalized persistent search and offline reopen."""

    # Arrange
    store, _, _ = semantic_library
    service = SemanticService(store, use_faiss=use_faiss)
    provider = FakeCLIP()

    # Act
    index_result = service.index(provider, config(), threading.Event())

    # Assert
    assert index_result == (4, 0)

    # Act
    hits = service.search(provider, "beach", SearchFilters(), threading.Event())

    # Assert
    assert len(hits) == 4
    assert [hit.score for hit in hits[:2]] == pytest.approx([1, 1])
    assert hits[2].score == pytest.approx(0)

    # Arrange
    updates: list[tuple[str, int, int]] = []

    def record_progress(phase: str, checked: int, total: int) -> None:
        """Retain structured progress for a fully cached run."""
        updates.append((phase, checked, total))

    # Act
    index_result_2 = service.index(
        provider, config(), threading.Event(), photo_progress=record_progress
    )

    # Assert
    assert index_result_2 == (0, 0)
    assert updates[:5] == [("Checking photos", checked, 4) for checked in range(5)]
    assert updates[5:] == [("Building vector index", 0, 0)]
    assert provider.images == 4

    # Arrange
    reopened = SemanticService(store, use_faiss=use_faiss)

    # Act
    again = reopened.search(provider, "beach", SearchFilters(), threading.Event())

    # Assert
    assert [h.photo_id for h in again[:2]] == [h.photo_id for h in hits[:2]]

    # Act
    with store.session() as session:
        rows = list(session.scalars(select(ImageEmbedding)))

    # Assert
    assert len(rows) == 4
    assert all(
        sum(v * v for v in json.loads(Path(row.path).read_text())) == pytest.approx(1)
        for row in rows
    )
    assert all(Path(row.path).stat().st_mode & 0o077 == 0 for row in rows)


def test_tags_accept_reject_and_manual_survive_reprocessing(
    semantic_library: tuple[Store, SemanticService, Path],
) -> None:
    """Verify tags accept reject and manual survive reprocessing."""

    # Arrange
    store, service, _ = semantic_library
    provider = FakeCLIP()

    # Act
    service.index(provider, config(), threading.Event())
    photo = store.page(query="image-0")[0]
    tags = TagService(store)
    beach = tags.tags(photo.id)[0]

    # Assert
    assert beach.name == "Beach" and beach.source == "ai" and beach.status == "suggested"

    # Arrange
    tags.review(photo.id, beach.id, False)
    tags.add(photo.id, "My holiday")

    # Act
    service.index(provider, replace(config(), tag_threshold=0.1), threading.Event())

    # Assert
    assert [t.name for t in tags.tags(photo.id)] == ["My holiday"]
    assert next(t for t in tags.tags(photo.id, True) if t.id == beach.id).status == "rejected"

    # Arrange
    tags.review(photo.id, beach.id, True)

    # Act
    service.index(provider, replace(config(), auto_tags=False), threading.Event())

    # Assert
    assert {t.name for t in tags.tags(photo.id)} == {"Beach", "My holiday"}
    assert provider.images == 4
    assert tags.tags(photo.id)[0].source == "ai"


def test_combined_sql_filters_are_separate_from_similarity(
    semantic_library: tuple[Store, SemanticService, Path],
) -> None:
    """Verify combined sql filters are separate from similarity."""

    # Arrange
    from test_faces import FakeProvider

    store, service, _ = semantic_library
    provider = FakeCLIP()
    service.index(provider, config(), threading.Event())
    faces = FaceService(store)
    faces.index(FakeProvider(), threading.Event())
    faces.cluster(0.7, threading.Event())
    person = faces.people(include_ignored=True)[0]
    faces.rename(person.id, "Alice")
    photo_id = faces.faces(person_id=person.id)[0].photo_id
    tags = TagService(store)
    tags.add(photo_id, "Holiday")
    tags.add_album(photo_id, "Summer")

    # Act
    store.favorite(photo_id)
    with store.session.begin() as session:
        session.get_one(Photo, photo_id).metadata_json = json.dumps(
            {"Make": "Canon", "Model": "EOS 80D"}
        )
    filters = SearchFilters(
        person="Alice",
        after="2024-01-01",
        before="2024-12-31",
        favorites=True,
        tags=("holiday",),
        camera="Canon EOS",
        album="summer",
    )

    # Assert
    assert [
        hit.photo_id for hit in service.search(provider, "beach", filters, threading.Event())
    ] == [photo_id]
    assert [p.id for p in store.page(filters=filters)] == [photo_id]
    assert store.count(filters=filters) == 1
    assert not service.search(
        provider,
        "beach",
        replace(filters, after="2025-01-01", before="2025-12-31"),
        threading.Event(),
    )
    assert not service.search(
        provider, "beach", SearchFilters(tags=("Mountain",)), threading.Event()
    )
    assert service.search(provider, "", filters, threading.Event())[0].photo_id == photo_id


def test_snapshot_recovery_cancellation_and_changed_photos(
    semantic_library: tuple[Store, SemanticService, Path],
) -> None:
    """Verify snapshot recovery cancellation and changed photos."""

    # Arrange
    store, service, root = semantic_library
    provider = FakeCLIP()
    cancel = threading.Event()

    # Act
    index_result = service.index(provider, config(), cancel, lambda _: cancel.set())

    # Assert
    assert index_result == (1, 0)

    # Arrange
    cancel.clear()

    # Act
    index_result_2 = service.index(provider, config(), cancel)

    # Assert
    assert index_result_2 == (3, 0)

    # Act
    index = service.vector_index(provider.model_id)

    # Assert
    assert index.directory is not None

    # Act
    (index.directory / "vectors.jsonl").write_text("broken")

    # Assert
    assert len(service.search(provider, "beach", SearchFilters(), cancel)) == 4

    # Arrange
    photo = store.page()[0]
    with store.session() as session:
        row = session.get_one(ImageEmbedding, (photo.id, provider.model_id))
        Path(row.path).write_text("corrupt")

    # Act
    index_result_3 = service.index(provider, config(), cancel)

    # Assert
    assert index_result_3 == (1, 0)

    # Arrange
    Image.new("RGB", (150, 100), "red").save(photo.path)

    # Act
    scan(store, root, root.parent / "cache", cancel)

    # Assert
    assert len(service.search(provider, "beach", SearchFilters(), cancel)) == 3

    # Act
    index_result_4 = service.index(provider, config(), cancel)

    # Assert
    assert index_result_4 == (1, 0)
    assert len(service.search(provider, "beach", SearchFilters(), cancel)) == 4


def test_model_spaces_never_mix_and_rank_order_persists(
    semantic_library: tuple[Store, SemanticService, Path],
) -> None:
    """Verify model spaces never mix and rank order persists."""

    # Arrange
    store, service, _ = semantic_library
    first = FakeCLIP()

    # Act
    service.index(first, config(), threading.Event())
    second = FakeCLIP()
    second.model_id = "synthetic-v2"

    # Assert
    assert not service.search(second, "beach", SearchFilters(), threading.Event())

    # Arrange
    service.index(second, config(), threading.Event())

    # Act
    hits = service.search(second, "mountain", SearchFilters(), threading.Event())
    ids = tuple(hit.photo_id for hit in hits)

    # Assert
    assert [p.id for p in store.page(ranked_ids=ids)] == list(ids)
    assert store.count(ranked_ids=()) == 0
    assert store.page(ranked_ids=()) == []


def test_switching_models_refreshes_tags_using_cached_vectors(
    semantic_library: tuple[Store, SemanticService, Path],
) -> None:
    """Restore a prior model's suggestions even if the intervening model produced zero tags."""
    # Arrange
    store, service, _ = semantic_library
    first, second = FakeCLIP(), FakeCLIP()
    second.model_id = "synthetic-v2"
    tags = TagService(store)
    photo = store.page()[0]
    tags.add(photo.id, "Manual label")

    # Act
    first_result = service.index(first, config(), threading.Event())
    before = tags.tags(photo.id)

    # Assert
    assert first_result == (4, 0)
    assert any(tag.status == "suggested" for tag in before)

    # Act
    second_result = service.index(second, replace(config(), auto_tags=False), threading.Event())
    between = tags.tags(photo.id)

    # Assert
    assert second_result == (4, 0)
    assert [tag.name for tag in between] == ["Manual label"]

    # Act
    restored_result = service.index(first, config(), threading.Event())
    restored = tags.tags(photo.id)

    # Assert
    assert restored_result == (4, 0)
    assert first.images == 4
    assert restored == before


def test_optional_settings_and_user_organization_survive_migration(
    semantic_library: tuple[Store, SemanticService, Path],
) -> None:
    """Verify optional settings and user organization survive migration."""

    # Arrange
    store, service, _ = semantic_library

    # Act
    observed_load_semantic_config_1 = load_semantic_config(store)

    # Assert
    assert not observed_load_semantic_config_1.enabled

    # Arrange
    save_semantic_config(store, config())

    # Act
    observed_load_semantic_config_2 = load_semantic_config(store)

    # Assert
    assert observed_load_semantic_config_2 == config()

    # Arrange
    photo = store.page()[0]
    TagService(store).add(photo.id, "Keep")
    with store.engine.begin() as connection:
        connection.exec_driver_sql("UPDATE alembic_version SET version_num='0003_faces'")
    store.engine.dispose()

    # Act
    reopened = Store(Path(str(store.engine.url.database)))

    # Assert
    assert TagService(reopened).tags(photo.id)[0].name == "Keep"


def test_vector_rebuild_cancellation_preserves_existing_snapshot(
    semantic_library: tuple[Store, SemanticService, Path],
) -> None:
    """Verify vector rebuild cancellation preserves existing snapshot."""

    # Arrange
    from concurrent.futures import CancelledError

    store, service, _ = semantic_library
    provider = FakeCLIP()

    # Act
    service.index(provider, config(), threading.Event())
    index = service.vector_index(provider.model_id)
    pointer = (index.root / "current.json").read_bytes()
    cancel = threading.Event()

    def cancelled_source() -> Iterator[VectorRecord]:
        """Yield generated vector records until the test cancels snapshot publication."""
        for record in service.records(provider.model_id):
            yield record
            cancel.set()

    # Act / Assert
    with pytest.raises(CancelledError):
        index.rebuild(cancelled_source, cancel)
    assert (index.root / "current.json").read_bytes() == pointer
    assert not list(index.root.glob(".build-*"))
    assert len(service.search(provider, "beach", SearchFilters(), threading.Event())) == 4


def test_failed_image_retries_without_losing_user_data(
    semantic_library: tuple[Store, SemanticService, Path],
) -> None:
    """Verify failed image retries without losing user data."""

    # Arrange
    store, service, root = semantic_library

    class Broken(FakeCLIP):
        """Represent broken state and behavior."""

        def encode_image(self, image: Image.Image) -> NoReturn:
            """Encode the synthetic image into a deterministic test embedding."""
            raise ValueError("synthetic inference failure")

    photo = store.page()[0]
    tags = TagService(store)
    tags.add(photo.id, "My tag")
    before = {path.name: path.read_bytes() for path in root.iterdir()}

    # Act
    index_result = service.index(Broken(), config(), threading.Event())

    # Assert
    assert index_result == (0, 4)
    assert not list(service.records(Broken.model_id))

    # Act
    index_result_2 = service.index(FakeCLIP(), config(), threading.Event())

    # Assert
    assert index_result_2 == (4, 0)
    assert any(tag.name == "My tag" and tag.source == "user" for tag in tags.tags(photo.id))
    assert {path.name: path.read_bytes() for path in root.iterdir()} == before


def test_empty_catalog_and_date_filter_boundaries(tmp_path: Path) -> None:
    """Verify empty catalog and date filter boundaries."""

    # Arrange
    store = Store(tmp_path / "db")
    service = SemanticService(store)

    # Act
    index_result = service.index(FakeCLIP(), config(), threading.Event())

    # Assert
    assert index_result == (0, 0)
    assert not service.search(
        FakeCLIP(), "beach", SearchFilters(before="9999-12-31"), threading.Event()
    )

    # Act / Assert
    with pytest.raises(ValueError):
        SearchFilters(after="2025-02-30").validate()

    # Act / Assert
    with pytest.raises(ValueError):
        SearchFilters(after="2025-01-01", before="2024-12-31").validate()


def test_phase2_only_catalog_upgrade_preserves_people_and_corrections(
    semantic_library: tuple[Store, SemanticService, Path],
) -> None:
    """Verify phase2 only catalog upgrade preserves people and corrections."""

    # Arrange
    from test_faces import FakeProvider

    from focal.database.store import Face, FaceRejection

    store, _, _ = semantic_library
    faces = FaceService(store)
    faces.index(FakeProvider(), threading.Event())
    faces.cluster(0.7, threading.Event())
    alice = faces.people(include_ignored=True)[0]
    faces.rename(alice.id, "Alice")
    face = faces.faces(person_id=alice.id)[0]
    split_id = faces.assign([face.id], reject_current=True)

    # Act
    store.favorite(face.photo_id)
    with store.engine.begin() as connection:
        for table in ("photo_tags", "album_members", "image_embeddings", "tags", "albums"):
            connection.exec_driver_sql(f"DROP TABLE {table}")
        connection.exec_driver_sql("UPDATE alembic_version SET version_num='0003_faces'")
    store.engine.dispose()
    reopened = Store(Path(str(store.engine.url.database)))

    # Assert
    with reopened.session() as session:
        assert session.get_one(Face, face.id).person_id == split_id
        assert session.get_one(Face, face.id).locked
        assert session.get_one(FaceRejection, (face.id, alice.id))
    assert reopened.page(favorites=True)[0].id == face.photo_id

    # Arrange
    service = SemanticService(reopened)

    # Act
    index_result = service.index(FakeCLIP(), config(), threading.Event())

    # Assert
    assert index_result == (4, 0)


def test_corrupt_faiss_file_is_rebuilt_before_deserialization(
    semantic_library: tuple[Store, SemanticService, Path],
) -> None:
    """Verify corrupt faiss file is rebuilt before deserialization."""

    # Arrange
    pytest.importorskip("faiss")
    _, service, _ = semantic_library
    provider = FakeCLIP()

    # Act
    service.index(provider, config(), threading.Event())
    index = service.vector_index(provider.model_id)

    # Assert
    assert index.loaded is not None
    assert index.directory is not None

    # Arrange
    path = index.directory / "index.faiss"

    # Act
    path.write_bytes(b"invalid binary index")

    # Assert
    assert len(service.search(provider, "beach", SearchFilters(), threading.Event())) == 4
    assert service.vector_index(provider.model_id).loaded.ntotal == 4


class ExploreCLIP(FakeCLIP):
    """Model two groups of similar photos with a modest difference in predicted appeal."""

    def encode_image(self, image: Image.Image) -> tuple[float, ...]:
        """Give the second group a distinct embedding with slightly lower appeal."""
        vector = super().encode_image(image)
        return (1.0, 0.0) if vector[0] else (0.85, (1 - 0.85**2) ** 0.5)

    def encode_text(self, texts: list[str]) -> list[tuple[float, ...]]:
        """Map positive and negative aesthetic prompts to opposing directions."""
        self.queries.extend(texts)
        return [
            (
                (-1.0, 0.0)
                if any(word in prompt for word in ("unremarkable", "poorly", "blurry"))
                else (1.0, 0.0)
            )
            for prompt in texts
        ]


@pytest.mark.parametrize("use_faiss", [True, False])
def test_explore_varies_top_results_and_excludes_ineligible_photos(
    semantic_library: tuple[Store, SemanticService, Path], use_faiss: bool
) -> None:
    """Keep the strongest photo first, diversify the next result, and honor visibility and versions."""
    # Arrange
    store, _, _ = semantic_library
    service = SemanticService(store, use_faiss=use_faiss)
    provider = ExploreCLIP()
    cancel = threading.Event()
    service.index(provider, SemanticConfig(auto_tags=False), cancel)

    # Act
    appeal_only = service.search(provider, "appeal", SearchFilters(), cancel, limit=4)
    ranked = service.explore(provider, cancel, limit=4)

    # Assert
    assert [hit.score for hit in appeal_only] == pytest.approx([1.0, 1.0, 0.85, 0.85])
    assert ranked[:2] == [appeal_only[0], appeal_only[2]]
    assert {hit.photo_id for hit in ranked} == {hit.photo_id for hit in appeal_only}
    assert provider.images == 4

    # Arrange
    with store.session.begin() as session:
        session.get_one(Photo, ranked[0].photo_id).trashed = True
        session.get_one(Photo, ranked[1].photo_id).checksum = "new-photo-version"
        session.get_one(Photo, ranked[2].photo_id).missing = True

    # Act
    refreshed = service.explore(provider, cancel)

    # Assert
    assert refreshed == [ranked[3]]
    assert provider.images == 4


@pytest.mark.parametrize("backend", ["live", "snapshot", "faiss"])
def test_explore_excludes_text_heavy_images_before_filling_candidate_pool(
    tmp_path: Path, backend: str
) -> None:
    """Keep lower-ranked ordinary photos in Explore even when forwarded cards dominate the top hits."""
    # Arrange
    if backend == "faiss":
        pytest.importorskip("faiss")
    root = tmp_path / "photos"
    dataset(root, 6)
    store = Store(tmp_path / "db")
    cancel = threading.Event()
    scan(store, root, tmp_path / "cache", cancel)
    service = SemanticService(store, use_faiss=backend == "faiss")

    class ForwardedCardProvider(ExploreCLIP):
        """Give synthetic cards the highest appeal while making them distinctly text-heavy."""

        def encode_image(self, image: Image.Image) -> tuple[float, ...]:
            """Use the fixture's red channel to separate four cards from two camera photos."""
            self.images += 1
            pixel = image.getpixel((0, 0))
            assert isinstance(pixel, tuple)
            return (1.0, 0.0) if pixel[0] < 105 else (0.7, 0.7)

        def encode_text(self, texts: list[str]) -> list[tuple[float, ...]]:
            """Separate text-heavy prompts from natural-photo prompts in the fixture's model space."""
            return [
                (
                    (0.7, 0.7)
                    if prompt.startswith(
                        ("a natural camera", "an everyday photograph", "a candid photograph")
                    )
                    else vector
                )
                for prompt, vector in zip(texts, super().encode_text(texts), strict=True)
            ]

    provider = ForwardedCardProvider()
    service.index(provider, SemanticConfig(auto_tags=False), cancel)
    filenames = {photo.id: photo.filename for photo in store.page()}

    # Act
    ranked = service.explore(provider, cancel, limit=1, live=backend == "live")
    unfiltered = service.search(provider, "appeal", SearchFilters(), cancel, limit=6)

    # Assert
    assert [filenames[hit.photo_id] for hit in ranked] == ["image-4.jpg"]
    assert {filenames[hit.photo_id] for hit in unfiltered[:4]} == {
        f"image-{number}.jpg" for number in range(4)
    }
    assert provider.images == 6


def test_document_estimates_backfill_and_honor_corrections(
    semantic_library: tuple[Store, SemanticService, Path],
) -> None:
    """Classify cached embeddings and honor manual exclusions and changed checksums."""
    # Arrange
    store, service, _ = semantic_library

    class DocumentCLIP(FakeCLIP):
        """Use the first synthetic image direction as evidence for documents."""

        def encode_text(self, texts: list[str]) -> list[tuple[float, ...]]:
            """Map the document comparison to opposite directions for this fixture."""
            if texts[0].startswith("a scanned paper document"):
                document: tuple[float, ...] = (1.0, 0.0, 0.0)
                other: tuple[float, ...] = (0.0, 1.0, 0.0)
                return [document] * 4 + [other] * 3
            return super().encode_text(texts)

    provider = DocumentCLIP()
    cancel = threading.Event()
    settings = SemanticConfig(auto_tags=False)
    service.index(provider, settings, cancel)
    with store.session.begin() as session:
        for embedding in session.scalars(select(ImageEmbedding)):
            embedding.is_document = None
    documents = SearchFilters(documents_only=True)

    # Act
    result = service.index(provider, settings, cancel)
    detected = store.page(filters=documents)

    # Assert
    assert result == (4, 0)
    assert provider.images == 4
    assert [photo.filename for photo in detected] == ["image-0.jpg", "image-1.jpg"]

    # Act
    TagService(store).set_manual_tag([detected[0].id], "document", accepted=False)
    after_review = store.page(filters=documents)
    with store.session.begin() as session:
        current = session.get(Photo, detected[1].id)
        assert current is not None
        current.checksum = "changed"
    after_change = store.page(filters=documents)

    # Assert
    assert [photo.id for photo in after_review] == [detected[1].id]
    assert after_change == []
