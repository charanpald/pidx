"""Verify faces behavior with synthetic local fixtures."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import NoReturn

import pytest
from PIL import Image
from sqlalchemy import select
from test_core import dataset

from focal.ai import faces as face_module
from focal.ai.clustering import normalize
from focal.ai.faces import FaceService
from focal.ai.models import CoverPose, Detection, FaceBox, FaceConfig, load_config, save_config
from focal.core.scanner import scan
from focal.database.store import Face, FaceRejection, Photo, Store


class FakeProvider:
    """Return deterministic detections without loading or downloading model weights."""

    model_id = "synthetic-v1"

    def __init__(self) -> None:
        """Start the deterministic test provider with no recorded inference calls."""
        self.calls = 0

    def detect(self, image: Image.Image) -> list[Detection]:
        """Return deterministic face boxes and embeddings for the synthetic image."""
        self.calls += 1
        pixel = image.getpixel((0, 0))
        assert isinstance(pixel, tuple), "Synthetic provider expects an RGB image"
        vector = (3.0, 0.0, 0.0) if pixel[0] < 45 else (0.0, 4.0, 0.0)
        return [Detection((0.1, 0.1, 0.6, 0.7), vector, 0.99)]


@pytest.fixture
def library(tmp_path: Path) -> tuple[Store, FaceService, Path]:
    """Prepare synthetic catalog records and injected local services for a test."""
    root = tmp_path / "photos"
    dataset(root)
    store = Store(tmp_path / "catalog.sqlite")
    # These tests exercise grouping/corrections independently of the minimum-size filter.
    save_config(store, FaceConfig(minimum_faces=1))
    scan(store, root, tmp_path / "cache", threading.Event())
    return store, FaceService(store), root


def test_index_cluster_and_cache(
    library: tuple[Store, FaceService, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Group compatible detections and reuse their normalized vectors during the pass."""

    # Arrange
    store, service, _ = library
    provider = FakeProvider()
    read = face_module.read_embedding
    reads: list[str] = []

    def record_embedding(path: str) -> tuple[float, ...]:
        """Count reads while retaining the production validation and normalization."""
        reads.append(path)
        return read(path)

    monkeypatch.setattr(face_module, "read_embedding", record_embedding)

    # Act
    index_result = service.index(provider, threading.Event())

    # Assert
    assert index_result == (4, 0)

    # Act
    cluster_result = service.cluster(0.7, threading.Event())

    # Assert
    assert cluster_result == 4
    assert len(reads) == len(set(reads)) == 4

    # Act
    people = service.people()

    # Assert
    assert [card.count for card in people] == [2, 2]
    assert all(card.name.startswith("Person ") for card in people)

    # Act
    with store.session() as session:
        faces = list(session.scalars(select(Face)))

    # Assert
    assert len(faces) == 4
    for face in faces:
        assert sum(
            v * v for v in json.loads(Path(face.embedding_path).read_text())
        ) == pytest.approx(1)
        assert Path(face.thumbnail).exists()
        assert face.model_id == provider.model_id
        assert Path(face.embedding_path).stat().st_mode & 0o077 == 0

    # Arrange
    updates: list[tuple[str, int, int]] = []

    def record_progress(phase: str, checked: int, total: int) -> None:
        """Retain structured progress for a fully cached run."""
        updates.append((phase, checked, total))

    # Act
    index_result_2 = service.index(provider, threading.Event(), photo_progress=record_progress)

    # Assert
    assert index_result_2 == (0, 0)
    assert updates[:5] == [("Checking photos", checked, 4) for checked in range(5)]
    assert provider.calls == 4

    # Act
    cluster_result_2 = service.cluster(0.7, threading.Event())

    # Assert
    assert cluster_result_2 == 0
    assert store.count(person_id=people[0].id) == 2
    assert len(store.page(person_id=people[0].id)) == 2


def test_corrections_survive_regroup_and_reprocessing(
    library: tuple[Store, FaceService, Path],
) -> None:
    """Verify corrections survive regroup and reprocessing."""

    # Arrange
    store, service, _ = library
    provider = FakeProvider()
    service.index(provider, threading.Event())
    service.cluster(0.7, threading.Event())
    alice = service.people()[0]
    service.rename(alice.id, "Alice")
    faces = service.faces(person_id=alice.id)

    # Act
    separated = service.assign([faces[0].id], reject_current=True)

    # Assert
    assert separated != alice.id
    with store.session() as session:
        assert session.get_one(FaceRejection, (faces[0].id, alice.id))

    # Arrange
    service.ignore([faces[1].id])

    # Act
    service.cluster(0.1, threading.Event(), regroup=True)

    # Assert
    assert service.faces(person_id=separated)[0].locked
    assert not service.faces(person_id=alice.id)
    # Missing assets trigger re-inference, preserving the same IDs and all user corrections.
    # Arrange
    with store.session() as session:
        face = session.get_one(Face, faces[0].id)
        Path(face.embedding_path).write_text("corrupt")
    service.index(provider, threading.Event())

    # Act
    service.cluster(0.1, threading.Event(), regroup=True)

    # Assert
    with store.session() as session:
        assert session.get_one(Face, faces[0].id).person_id == separated
        assert session.get_one(Face, faces[1].id).ignored
        assert session.get_one(FaceRejection, (faces[0].id, alice.id))
    # Ignoring never deletes a detection; restoration is explicit.
    # Act
    service.ignore([faces[1].id], False)

    # Assert
    assert service.faces(person_id=alice.id)[0].locked

    # Act
    reopened = FaceService(Store(Path(str(store.engine.url.database))))

    # Assert
    assert any(card.name == "Alice" for card in reopened.people())


def test_merge_persists_and_reject_is_not_undone(library: tuple[Store, FaceService, Path]) -> None:
    """Verify merge persists and reject is not undone."""

    # Arrange
    store, service, _ = library
    service.index(FakeProvider(), threading.Event())
    service.cluster(0.7, threading.Event())
    a, b = service.people()
    face = service.faces(person_id=a.id)[0]
    split = service.assign([face.id], reject_current=True)

    # Act
    service.merge(split, a.id)

    # Assert
    with store.session() as session:
        assert session.get_one(Face, face.id).person_id == a.id
        assert session.get_one(Face, face.id).locked
        assert session.get(FaceRejection, (face.id, a.id)) is None

    # Arrange
    service.merge(a.id, b.id)

    # Act
    service.cluster(0.99, threading.Event(), regroup=True)

    # Assert
    assert len(service.people()) == 1
    assert service.people()[0].count == 4

    # Act / Assert
    with pytest.raises(ValueError):
        service.merge(b.id, b.id)


def test_same_photo_faces_never_auto_merge(library: tuple[Store, FaceService, Path]) -> None:
    """Verify same photo faces never auto merge."""

    # Arrange
    store, service, _ = library

    class Twins(FakeProvider):
        """Represent twins state and behavior."""

        def detect(self, image: Image.Image) -> list[Detection]:
            """Return deterministic face boxes and embeddings for the synthetic image."""
            return [
                Detection((0.0, 0.0, 0.4, 0.8), (1.0, 0.0), 0.9),
                Detection((0.5, 0.0, 0.9, 0.8), (1.0, 0.0), 0.9),
            ]

    service.index(Twins(), threading.Event())

    # Act
    service.cluster(0.7, threading.Event())
    with store.session() as session:
        rows = list(session.execute(select(Face.photo_id, Face.person_id)))

    # Assert
    assert len(rows) == 8
    assert all(person_id is not None for _, person_id in rows)
    assert len(set(rows)) == len(rows)


def test_zero_faces_cache_failure_retry_and_cancellation(
    library: tuple[Store, FaceService, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify zero faces cache failure retry and cancellation."""

    # Arrange
    store, service, _ = library

    class Empty(FakeProvider):
        """Represent empty state and behavior."""

        def detect(self, image: Image.Image) -> list[Detection]:
            """Return deterministic face boxes and embeddings for the synthetic image."""
            self.calls += 1
            return []

    provider = Empty()

    # Act
    index_result = service.index(provider, threading.Event())

    # Assert
    assert index_result == (4, 0)

    # Act
    index_result_2 = service.index(provider, threading.Event())

    # Assert
    assert index_result_2 == (0, 0)
    assert provider.calls == 4
    assert not service.people()

    # Arrange
    provider.model_id = "synthetic-v2"

    def broken(image: Image.Image) -> NoReturn:
        """Simulate provider failure without modifying completed catalog work."""
        raise ValueError("inference failed")

    monkeypatch.setattr(provider, "detect", broken)

    # Act
    index_result_3 = service.index(provider, threading.Event())

    # Assert
    assert index_result_3 == (0, 4)

    # Arrange
    replacement = FakeProvider()
    replacement.model_id = "synthetic-v2"
    cancel = threading.Event()

    # Act
    index_result_4 = service.index(replacement, cancel, lambda _: cancel.set())

    # Assert
    assert index_result_4 == (1, 0)

    # Arrange
    cancel.clear()

    # Act
    index_result_5 = service.index(replacement, cancel)

    # Assert
    assert index_result_5 == (3, 0)

    # Act
    cluster_result = service.cluster(0.7, cancel)

    # Assert
    assert cluster_result == 4
    assert store.count() == 4


def test_model_version_and_changed_files_keep_corrections_history(
    library: tuple[Store, FaceService, Path],
) -> None:
    """Verify model version and changed files keep corrections history."""

    # Arrange
    store, service, root = library
    provider = FakeProvider()
    service.index(provider, threading.Event())
    service.cluster(0.7, threading.Event())
    person = service.people()[0]
    service.rename(person.id, "Alice")
    old_face = service.faces(person_id=person.id)[0]
    with store.session() as session:
        path = session.get_one(Face, old_face.id).photo_id
    photo = next(photo for photo in store.page() if photo.id == path)
    Image.new("RGB", (300, 200), "white").save(photo.path)

    # Act
    scan(store, root, root.parent / "cache", threading.Event())

    # Assert
    assert not service.faces(photo_id=photo.id)

    # Act
    service.index(provider, threading.Event())

    # Assert
    with store.session() as session:
        assert session.get_one(Face, old_face.id).locked
        assert not session.get_one(Face, old_face.id).active
    # Incompatible model spaces form new anonymous groups; old corrections remain archived.
    # Arrange
    provider.model_id = "different-model"
    service.index(provider, threading.Event())

    # Act
    service.cluster(0.7, threading.Event())

    # Assert
    assert all(face.name != "Alice" for face in service.faces(photo_id=photo.id))


def test_model_settings_are_optional_and_licenses_required(tmp_path: Path) -> None:
    """Verify model settings are optional and licenses required."""

    # Arrange
    store = Store(tmp_path / "db")

    # Act
    observed_load_config_1 = load_config(store)

    # Assert
    assert not observed_load_config_1.enabled

    # Act / Assert
    with pytest.raises(ValueError, match="license"):
        save_config(store, FaceConfig(enabled=True))

    # Arrange
    detector, recognizer = tmp_path / "det.onnx", tmp_path / "rec.onnx"
    detector.write_bytes(b"synthetic")
    recognizer.write_bytes(b"synthetic")
    config = FaceConfig(
        enabled=True,
        detector=str(detector),
        recognizer=str(recognizer),
        license_accepted=True,
        license_note="Synthetic local fixtures, test use",
    )
    save_config(store, config)

    # Act
    observed_load_config_2 = load_config(store)

    # Assert
    assert observed_load_config_2 == config

    # Arrange
    save_config(store, replace(config, enabled=False))

    # Act
    observed_load_config_3 = load_config(store)

    # Assert
    assert not observed_load_config_3.enabled


@pytest.mark.parametrize("values", [(), (0.0, 0.0), (float("nan"), 1.0), (float("inf"),)])
def test_invalid_embeddings_rejected(values: tuple[float, ...]) -> None:
    """Verify empty, zero-length, NaN and infinite embedding vectors are rejected."""

    # Arrange
    # Act / Assert
    with pytest.raises(ValueError):
        normalize(values)


def test_bad_detection_leaves_no_partial_face_assets(
    library: tuple[Store, FaceService, Path],
) -> None:
    """Verify bad detection leaves no partial face assets."""

    # Arrange
    _, service, _ = library

    class Bad(FakeProvider):
        """Represent bad state and behavior."""

        def detect(self, image: Image.Image) -> list[Detection]:
            """Return deterministic face boxes and embeddings for the synthetic image."""
            return [
                Detection((0.0, 0.0, 0.4, 0.8), (1.0, 0.0), 0.9),
                Detection((0.5, 0.0, 0.9, 0.8), (0.0, 0.0), 0.9),
            ]

    # Act
    index_result = service.index(Bad(), threading.Event())

    # Assert
    assert index_result == (0, 4)
    assert not list(service.assets.iterdir())

    # Act
    index_result_2 = service.index(FakeProvider(), threading.Event())

    # Assert
    assert index_result_2 == (4, 0)
    assert len(list(service.assets.iterdir())) == 8


def test_upgrade_from_phase1_catalog(library: tuple[Store, FaceService, Path]) -> None:
    """Verify upgrade from phase1 catalog."""

    # Arrange
    store, _, _ = library
    photo = store.page()[0]

    # Act
    store.favorite(photo.id)
    with store.engine.begin() as connection:
        for table in ("face_rejections", "face_runs", "faces", "people", "settings"):
            connection.exec_driver_sql(f"DROP TABLE {table}")
        connection.exec_driver_sql("UPDATE alembic_version SET version_num='0002_catalog_indexes'")
    store.engine.dispose()
    upgraded = Store(Path(str(store.engine.url.database)))

    # Assert
    assert upgraded.page(favorites=True)[0].id == photo.id

    # Arrange
    service = FaceService(upgraded)

    # Act
    index_result = service.index(FakeProvider(), threading.Event())

    # Assert
    assert index_result == (4, 0)

    # Act
    cluster_result = service.cluster(0.7, threading.Event())

    # Assert
    assert cluster_result == 4


def test_face_processing_never_changes_originals(library: tuple[Store, FaceService, Path]) -> None:
    """Verify face processing never changes originals."""

    # Arrange
    _, service, root = library
    before = {path.name: path.read_bytes() for path in root.iterdir()}
    service.index(FakeProvider(), threading.Event())
    service.cluster(0.7, threading.Event())
    first = service.people()[0]
    service.rename(first.id, "Alice")
    service.assign([service.faces(person_id=first.id)[0].id], reject_current=True)

    # Act
    service.cluster(0.1, threading.Event(), regroup=True)

    # Assert
    assert {path.name: path.read_bytes() for path in root.iterdir()} == before


def test_sensitive_catalog_uses_private_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify sensitive catalog uses private permissions."""

    # Arrange
    from focal.core.paths import xdg_path

    # Act
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    directory = xdg_path("XDG_DATA_HOME", ".local/share")
    database = directory / "library.sqlite"
    store = Store(database)

    # Assert
    assert directory.stat().st_mode & 0o077 == 0
    assert database.stat().st_mode & 0o077 == 0

    # Cleanup
    store.engine.dispose()


def test_cluster_uses_confirmed_pose_variations_after_a_merge(
    library: tuple[Store, FaceService, Path],
) -> None:
    """Keep new views together when a confirmed example matches better than the oldest face."""
    # Arrange
    store, service, _ = library
    service.index(FakeProvider(), threading.Event())
    with store.session() as session:
        faces = list(session.scalars(select(Face).order_by(Face.id)))
    for face, vector in zip(faces, ([1, 0], [0.5, 0.866], [0.45, 0.893], [0, -1]), strict=True):
        Path(face.embedding_path).write_text(json.dumps(vector))
    frontal = service.assign([faces[0].id])
    profile = service.assign([faces[1].id])
    service.merge(profile, frontal)

    # Act
    count = service.cluster(0.8, threading.Event())
    with store.session() as session:
        assignments = list(session.scalars(select(Face.person_id).order_by(Face.id)))

    # Assert
    assert count == 2
    assert assignments[:3] == [frontal, frontal, frontal]
    assert assignments[3] != frontal


def test_cluster_creates_a_suggestion_when_two_people_match_equally(
    library: tuple[Store, FaceService, Path],
) -> None:
    """Leave a close lookalike unconfirmed without choosing either named identity."""
    # Arrange
    store, service, _ = library
    service.index(FakeProvider(), threading.Event())
    with store.session() as session:
        faces = list(session.scalars(select(Face).order_by(Face.id)))
    for face, vector in zip(faces[:3], ([0.9, 0.4359], [0.9, -0.4359], [1, 0]), strict=True):
        Path(face.embedding_path).write_text(json.dumps(vector))
    first = service.assign([faces[0].id])
    second = service.assign([faces[1].id])
    service.rename(first, "First")
    service.rename(second, "Second")

    # Act
    service.cluster(0.8, threading.Event())
    with store.session() as session:
        assigned = session.get_one(Face, faces[2].id)

    # Assert
    assert assigned.person_id not in (None, first, second)
    assert not assigned.locked


def test_cluster_refreshes_representatives_after_catalog_write(
    library: tuple[Store, FaceService, Path],
) -> None:
    """A representative hidden during the pass cannot attract additional matches."""
    # Arrange
    store, service, _ = library
    service.index(FakeProvider(), threading.Event())
    with store.session() as session:
        faces = list(session.scalars(select(Face).order_by(Face.id)))
    for face in faces:
        Path(face.embedding_path).write_text("[1, 0]")

    def hide_first_photo(message: str) -> None:
        """Simulate a catalog change after the first assignment commits."""
        if message.startswith("Grouped 1 faces"):
            with store.session.begin() as session:
                session.get_one(Photo, faces[0].photo_id).trashed = True

    # Act
    count = service.cluster(0.9, threading.Event(), hide_first_photo)
    with store.session() as session:
        first, second, third, fourth = session.scalars(
            select(Face.person_id).order_by(Face.id)
        ).all()

    # Assert
    assert count == 4
    assert first != second
    assert second == third == fourth


@pytest.mark.parametrize(
    ("cue", "near_cosine", "expected"),
    [
        ("both", 0.89, "near"),
        ("date", 0.89, "separate"),
        ("gps", 0.89, "separate"),
        ("date", 0.79, "distant"),
    ],
)
def test_capture_context_ranks_only_eligible_face_matches(
    library: tuple[Store, FaceService, Path], cue: str, near_cosine: float, expected: str
) -> None:
    """Use nearby time or place as a tie-breaker without relaxing the cosine threshold."""
    # Arrange
    store, service, _ = library
    service.index(FakeProvider(), threading.Event())
    with store.session.begin() as session:
        nearby, distant, target, _ = session.scalars(select(Face).order_by(Face.id)).all()
        nearby_photo = session.get_one(Photo, nearby.photo_id)
        target_photo = session.get_one(Photo, target.photo_id)
        if cue in ("date", "both"):
            nearby_photo.capture = target_photo.capture = "2024:08:01 12:00:00"
            nearby_photo.metadata_json = target_photo.metadata_json = "{}"
        if cue in ("gps", "both"):
            nearby_photo.latitude = target_photo.latitude = 0.0
            nearby_photo.longitude, target_photo.longitude = 179.999, -179.999
    for face, similarity in ((nearby, near_cosine), (distant, 0.90), (target, 1.0)):
        Path(face.embedding_path).write_text(json.dumps([similarity, (1 - similarity**2) ** 0.5]))
    near_id = service.assign([nearby.id])
    distant_id = service.assign([distant.id])

    # Act
    service.cluster(0.8, threading.Event())
    with store.session() as session:
        grouped = session.get_one(Face, target.id).person_id

    # Assert
    if expected == "separate":
        assert grouped not in (None, near_id, distant_id)
    else:
        assert grouped == (near_id if expected == "near" else distant_id)


def test_people_examples_prefer_highest_scoring_current_face(
    library: tuple[Store, FaceService, Path],
) -> None:
    """Select a representative per group and replace it when its detection is ignored."""
    # Arrange
    store, service, _ = library
    service.index(FakeProvider(), threading.Event())
    service.cluster(0.7, threading.Event())
    person = service.people()[0]
    first, second = service.faces(person_id=person.id)
    with store.session.begin() as session:
        low_score = session.get_one(Face, first.id)
        low_score.score = 0.5

    # Act
    people = service.people()
    service.ignore([second.id])
    reviewed = service.people(include_ignored=True)

    # Assert
    assert people[0].example == second.thumbnail
    assert next(card for card in reviewed if card.id == person.id).example == first.thumbnail


def test_people_cover_prefers_quality_within_the_group_recent_window(
    library: tuple[Store, FaceService, Path],
) -> None:
    """Pick a strong recent crop and keep ignored detections out of its recency calculation."""
    # Arrange
    store, service, _ = library
    service.index(FakeProvider(), threading.Event())
    service.cluster(0.7, threading.Event())
    person = service.people()[0]
    old, preferred, latest, ignored = service.faces()
    service.assign([face.id for face in (old, preferred, latest, ignored)], person.id)
    service.ignore([ignored.id])
    with store.session.begin() as session:
        session.get_one(Photo, old.photo_id).capture = "2026:03:02 12:00:00"
        session.get_one(Photo, preferred.photo_id).capture = "2026-04-15T12:00:00"
        undated = session.get_one(Photo, latest.photo_id)
        undated.capture = ""
        undated.mtime_ns = int(datetime(2026, 6, 1, tzinfo=UTC).timestamp()) * 1_000_000_000
        session.get_one(Photo, ignored.photo_id).capture = "2026:12:01 12:00:00"
        for face, score in zip(
            (old, preferred, latest, ignored), (0.99, 0.93, 0.72, 1.0), strict=True
        ):
            session.get_one(Face, face.id).score = score

    # Act
    shown = service.people()
    reviewed = service.people(include_ignored=True)

    # Assert
    assert next(card for card in shown if card.id == person.id).example == preferred.thumbnail
    assert next(card for card in reviewed if card.id == person.id).example == preferred.thumbnail

    # Act
    service.ignore([preferred.id])
    shown = service.people()

    # Assert
    assert next(card for card in shown if card.id == person.id).example == latest.thumbnail


def test_people_cover_prefers_upright_frontal_portrait_crop(
    library: tuple[Store, FaceService, Path],
) -> None:
    """Choose a portrait-shaped frontal crop before stronger detections with weaker pose or shape."""
    # Arrange
    store, service, _ = library
    service.index(FakeProvider(), threading.Event())
    service.cluster(0.7, threading.Event())
    person = service.people()[0]
    portrait, landscape, profile, unknown = service.faces()
    service.assign([face.id for face in (portrait, landscape, profile, unknown)], person.id)
    with store.session.begin() as session:
        portrait_face = session.get_one(Face, portrait.id)
        portrait_face.cover_pose = CoverPose.FRONTAL
        portrait_face.score = 0.8
        portrait_face.y2 = 0.95
        session.get_one(Face, landscape.id).cover_pose = CoverPose.FRONTAL
        profile_face = session.get_one(Face, profile.id)
        profile_face.cover_pose = CoverPose.NOT_FRONTAL
        profile_face.y2 = 0.95
        session.get_one(Face, unknown.id).cover_pose = None

    # Act
    people = service.people()

    # Assert
    assert next(card for card in people if card.id == person.id).example == portrait.thumbnail


def test_legacy_face_pose_upgrade_preserves_corrections_and_assets(
    library: tuple[Store, FaceService, Path],
) -> None:
    """Backfill compatible legacy poses once without rerunning recognition or replacing assets."""
    # Arrange
    store, service, _ = library
    service.index(FakeProvider(), threading.Event())
    service.cluster(0.7, threading.Event())
    person = service.people()[0]
    face = service.faces(person_id=person.id)[0]
    service.confirm([face.id])
    assets = {path.name: path.read_bytes() for path in service.assets.iterdir()}
    with store.engine.begin() as connection:
        connection.exec_driver_sql("ALTER TABLE faces DROP COLUMN cover_pose")
        connection.exec_driver_sql("UPDATE alembic_version SET version_num='0009_remove_ratings'")
    database = Path(str(store.engine.url.database))
    store.engine.dispose()

    class PoseProvider(FakeProvider):
        """Supply detector poses and simulate one legacy box the detector cannot verify."""

        pose_calls = 0

        def detect_cover_poses(self, image: Image.Image) -> list[tuple[FaceBox, CoverPose]]:
            """Detect the original box except on the first call, where the box has shifted."""
            self.pose_calls += 1
            box = (0.25, 0.1, 0.6, 0.7) if self.pose_calls == 1 else (0.1, 0.1, 0.6, 0.7)
            return [(box, CoverPose.FRONTAL)]

    provider = PoseProvider()

    # Act
    store = Store(database)
    service = FaceService(store)
    first = service.index(provider, threading.Event())
    repeated = service.index(provider, threading.Event())
    with store.session() as session:
        poses = list(session.scalars(select(Face.cover_pose)))
        corrected = session.get_one(Face, face.id)

    # Assert
    assert first == repeated == (0, 0)
    assert provider.calls == 0 and provider.pose_calls == 4
    assert poses.count(CoverPose.FRONTAL) == 3 and poses.count(CoverPose.UNKNOWN) == 1
    assert corrected.locked and corrected.person_id == person.id
    assert {path.name: path.read_bytes() for path in service.assets.iterdir()} == assets
