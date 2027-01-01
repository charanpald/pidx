"""Define catalog entities and query visible photos with independent metadata filters."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Select,
    String,
    UniqueConstraint,
    case,
    create_engine,
    event,
    func,
    or_,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, aliased, mapped_column, sessionmaker
from sqlalchemy.sql.elements import ColumnElement, UnaryExpression
from sqlalchemy.sql.selectable import Exists

from focal.core.gazetteer import place_id
from focal.core.search import SearchFilters


class Base(DeclarativeBase):
    """Base mapping shared by the catalog ORM entities."""

    pass


class Photo(Base):
    """Catalog an original file and its non-destructive organization state."""

    __tablename__ = "photos"
    id: Mapped[int] = mapped_column(primary_key=True)
    path: Mapped[str] = mapped_column(String, unique=True)
    folder: Mapped[str] = mapped_column(String, index=True)
    filename: Mapped[str] = mapped_column(String, index=True)
    size: Mapped[int] = mapped_column(Integer)
    mtime_ns: Mapped[int] = mapped_column(Integer)
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    checksum: Mapped[str] = mapped_column(String, index=True)
    capture: Mapped[str] = mapped_column(String, default="")
    metadata_json: Mapped[str] = mapped_column(String, default="{}")
    thumbnail: Mapped[str] = mapped_column(String)
    imported: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    favorite: Mapped[bool] = mapped_column(Boolean, default=False)
    missing: Mapped[bool] = mapped_column(Boolean, default=False)
    trashed: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0")
    trash_emptied: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0")
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_video: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0")
    metadata_version: Mapped[int] = mapped_column(Integer, default=0, server_default="0")


def recoverable_trash() -> ColumnElement[bool]:
    """Match photos that are still available to restore from catalog Trash."""
    return Photo.trashed.is_(True) & Photo.trash_emptied.is_(False)


def visible_photo() -> ColumnElement[bool]:
    """Exclude missing originals and photos in catalog Trash from normal browsing."""
    return Photo.missing.is_(False) & Photo.trashed.is_(False)


class VideoTranscript(Base):
    """Record a completed Whisper result for one version of a video, including empty results."""

    __tablename__ = "video_transcripts"
    photo_id: Mapped[int] = mapped_column(
        ForeignKey("photos.id", ondelete="CASCADE"), primary_key=True
    )
    source_checksum: Mapped[str] = mapped_column(String)
    model_fingerprint: Mapped[str] = mapped_column(String)


class PhotoCaption(Base):
    """Store a reviewed catalog caption, with provenance for unchanged AI text."""

    __tablename__ = "photo_captions"
    photo_id: Mapped[int] = mapped_column(
        ForeignKey("photos.id", ondelete="CASCADE"), primary_key=True
    )
    text: Mapped[str] = mapped_column(String)
    search_text: Mapped[str] = mapped_column(String)
    source_checksum: Mapped[str | None] = mapped_column(String)
    model_fingerprint: Mapped[str | None] = mapped_column(String)


class PhotoOCR(Base):
    """Record OCR text for one source and engine version, including empty results."""

    __tablename__ = "photo_ocr"
    photo_id: Mapped[int] = mapped_column(
        ForeignKey("photos.id", ondelete="CASCADE"), primary_key=True
    )
    source_checksum: Mapped[str] = mapped_column(String)
    model_fingerprint: Mapped[str] = mapped_column(String)
    text: Mapped[str] = mapped_column(String)
    search_text: Mapped[str] = mapped_column(String)


def current_caption() -> ColumnElement[bool]:
    """Match written captions and AI captions for the current original version."""
    return PhotoCaption.source_checksum.is_(None) | (PhotoCaption.source_checksum == Photo.checksum)


class VideoSpeechSegment(Base):
    """Store a searchable line of private transcript with source-relative milliseconds."""

    __tablename__ = "video_speech_segments"
    photo_id: Mapped[int] = mapped_column(
        ForeignKey("video_transcripts.photo_id", ondelete="CASCADE"), primary_key=True
    )
    ordinal: Mapped[int] = mapped_column(primary_key=True)
    start_ms: Mapped[int] = mapped_column(Integer)
    end_ms: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(String)
    search_text: Mapped[str] = mapped_column(String)


class Folder(Base):
    """Record a library root selected for scanning and monitoring."""

    __tablename__ = "folders"
    path: Mapped[str] = mapped_column(String, primary_key=True)


class Person(Base):
    """Represent a suggested or user-corrected identity and merge history."""

    __tablename__ = "people"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String, default="")
    merged_into: Mapped[int | None] = mapped_column(ForeignKey("people.id"), nullable=True)
    hidden: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="0")


class Face(Base):
    """Store checksum-specific detections and references to private external assets."""

    __tablename__ = "faces"
    __table_args__ = (UniqueConstraint("photo_id", "model_id", "source_checksum", "ordinal"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    photo_id: Mapped[int] = mapped_column(ForeignKey("photos.id"), index=True)
    model_id: Mapped[str] = mapped_column(String, index=True)
    source_checksum: Mapped[str] = mapped_column(String)
    ordinal: Mapped[int] = mapped_column(Integer)
    x1: Mapped[float] = mapped_column(Float)
    y1: Mapped[float] = mapped_column(Float)
    x2: Mapped[float] = mapped_column(Float)
    y2: Mapped[float] = mapped_column(Float)
    score: Mapped[float] = mapped_column(Float)
    cover_pose: Mapped[int | None] = mapped_column(Integer, nullable=True)
    embedding_path: Mapped[str] = mapped_column(String)
    dimensions: Mapped[int] = mapped_column(Integer)
    thumbnail: Mapped[str] = mapped_column(String)
    person_id: Mapped[int | None] = mapped_column(ForeignKey("people.id"), index=True)
    locked: Mapped[bool] = mapped_column(Boolean, default=False)
    ignored: Mapped[bool] = mapped_column(Boolean, default=False)
    active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)


class FaceRejection(Base):
    """Retain a negative identity match across subsequent regrouping."""

    __tablename__ = "face_rejections"
    face_id: Mapped[int] = mapped_column(ForeignKey("faces.id"), primary_key=True)
    person_id: Mapped[int] = mapped_column(ForeignKey("people.id"), primary_key=True)


class FaceRun(Base):
    """Record completed face inference for one source and model fingerprint."""

    __tablename__ = "face_runs"
    photo_id: Mapped[int] = mapped_column(ForeignKey("photos.id"), primary_key=True)
    model_id: Mapped[str] = mapped_column(String, primary_key=True)
    source_checksum: Mapped[str] = mapped_column(String)
    completed: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)


class Setting(Base):
    """Persist a local application or provider configuration value."""

    __tablename__ = "settings"
    key: Mapped[str] = mapped_column(String, primary_key=True)
    value: Mapped[str] = mapped_column(String)


class ImageEmbedding(Base):
    """Reference an external, checksum-specific image vector and its provenance."""

    __tablename__ = "image_embeddings"
    __table_args__ = (Index("ix_image_embeddings_model_photo", "model_id", "photo_id"),)
    photo_id: Mapped[int] = mapped_column(ForeignKey("photos.id"), primary_key=True)
    model_id: Mapped[str] = mapped_column(String, primary_key=True)
    source_checksum: Mapped[str] = mapped_column(String)
    path: Mapped[str] = mapped_column(String)
    digest: Mapped[str] = mapped_column(String)
    dimensions: Mapped[int] = mapped_column(Integer)
    is_document: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    tag_signature: Mapped[str] = mapped_column(String, default="")


class Tag(Base):
    """Store the canonical name of a manual or suggested image label."""

    __tablename__ = "tags"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String)
    key: Mapped[str] = mapped_column(String, unique=True)


class PhotoTag(Base):
    """Retain tag provenance and accepted, rejected, or unreviewed decisions."""

    __tablename__ = "photo_tags"
    photo_id: Mapped[int] = mapped_column(ForeignKey("photos.id"), primary_key=True)
    tag_id: Mapped[int] = mapped_column(ForeignKey("tags.id"), primary_key=True)
    source: Mapped[str] = mapped_column(String)  # user / ai
    status: Mapped[str] = mapped_column(String)  # accepted / suggested / rejected
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_id: Mapped[str] = mapped_column(String, default="")
    source_checksum: Mapped[str] = mapped_column(String, default="")


def current_autotag() -> ColumnElement[bool]:
    """Match accepted AI tags and unreviewed suggestions for the current photo checksum."""
    return (PhotoTag.source == "ai") & (
        (PhotoTag.status == "accepted")
        | ((PhotoTag.status == "suggested") & (PhotoTag.source_checksum == Photo.checksum))
    )


class Album(Base):
    """Represent a named virtual photo collection without moving originals."""

    __tablename__ = "albums"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String)
    key: Mapped[str] = mapped_column(String, unique=True)


class AlbumMember(Base):
    """Associate a catalog photo with a virtual album."""

    __tablename__ = "album_members"
    photo_id: Mapped[int] = mapped_column(ForeignKey("photos.id"), primary_key=True)
    album_id: Mapped[int] = mapped_column(ForeignKey("albums.id"), primary_key=True)


class PerceptualHash(Base):
    """Cache a versioned similarity fingerprint for unchanged source bytes."""

    __tablename__ = "perceptual_hashes"
    photo_id: Mapped[int] = mapped_column(ForeignKey("photos.id"), primary_key=True)
    source_checksum: Mapped[str] = mapped_column(String)
    value: Mapped[str] = mapped_column(String)
    algorithm: Mapped[str] = mapped_column(String, default="dhash-v1")


class SimilarityRun(Base):
    """Track publication of a completed perceptual-similarity generation."""

    __tablename__ = "similarity_runs"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    distance: Mapped[int] = mapped_column(Integer)
    complete: Mapped[bool] = mapped_column(Boolean, default=False)


class SimilarMember(Base):
    """Associate a checksum-valid photo with a similarity representative."""

    __tablename__ = "similar_members"
    __table_args__ = (Index("ix_similar_run_leader", "run_id", "leader_id"),)
    run_id: Mapped[str] = mapped_column(ForeignKey("similarity_runs.id"), primary_key=True)
    photo_id: Mapped[int] = mapped_column(ForeignKey("photos.id"), primary_key=True)
    leader_id: Mapped[int] = mapped_column(ForeignKey("photos.id"))
    source_checksum: Mapped[str] = mapped_column(String)
    distance: Mapped[int] = mapped_column(Integer)


class BackgroundJob(Base):
    """Retain the state, attempts, and payload of resumable local work."""

    __tablename__ = "background_jobs"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    kind: Mapped[str] = mapped_column(String, index=True)
    key: Mapped[str] = mapped_column(String)
    payload: Mapped[str] = mapped_column(String, default="{}")
    state: Mapped[str] = mapped_column(String, index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    message: Mapped[str] = mapped_column(String, default="")
    updated: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)


def supported_people(minimum_faces: int) -> Select[int | None]:
    """Return visible identities with enough current support or a user correction.

    Automatic suppression is derived, never a permanent ignore: small groups remain
    available as clustering candidates and become visible when they gain matches.
    """
    face, photo, person = aliased(Face), aliased(Photo), aliased(Person)
    return (
        select(face.person_id)
        .join(photo, face.photo_id == photo.id)
        .join(person, face.person_id == person.id)
        .where(
            face.active.is_(True),
            face.source_checksum == photo.checksum,
            photo.missing.is_(False),
            photo.trashed.is_(False),
            face.ignored.is_(False),
            person.merged_into.is_(None),
            person.hidden.is_(False),
        )
        .group_by(face.person_id)
        .having(
            or_(
                func.count(face.id) >= minimum_faces,
                func.max(case((person.name != "", 1), else_=0)) == 1,
                func.max(case((face.locked.is_(True), 1), else_=0)) == 1,
            )
        )
    )


class Store:
    """Open a private SQLite catalog and provide short-lived query sessions."""

    def __init__(self, path: Path) -> None:
        """Open user-only SQLite storage, configure WAL sessions, and apply embedded migrations."""
        path.touch(mode=0o600, exist_ok=True)
        path.chmod(0o600)
        self.engine = create_engine(f"sqlite:///{path}", connect_args={"timeout": 30})

        @event.listens_for(self.engine, "connect")
        def configure(connection: sqlite3.Connection, _: object) -> None:
            """Configure the connection or watcher before starting catalog work."""
            connection.create_function("pidx_place", 2, place_id, deterministic=True)
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA busy_timeout=30000")

        self.session = sessionmaker(self.engine, expire_on_commit=False)
        # Schema revision is managed by Alembic, including on first launch.

        from focal.database.migrate import upgrade_database

        upgrade_database(self.engine)

    def photos_for_ai(self, filters: SearchFilters | None = None) -> tuple[int, Iterator[Photo]]:
        """Return the starting photo count and a bounded, newest-capture-first iterator.

        Equal capture times use ascending catalog IDs, matching normal library browsing.
        The ID ceiling excludes new imports until a subsequent pass. Each page closes its
        read session before inference begins.
        """
        with self.session() as session:
            count = select(func.max(Photo.id), func.count()).where(Photo.is_video.is_(False))
            upper_id, total = session.execute(self.filter_statement(count, filters)).one()

        def pages() -> Iterator[Photo]:
            """Advance through the indexed capture order without an offset or long transaction."""
            if upper_id is None:
                return
            statement = self.filter_statement(
                select(Photo).where(Photo.is_video.is_(False), Photo.id <= upper_id), filters
            ).order_by(Photo.capture.desc(), Photo.id)
            last: Photo | None = None
            while True:
                with self.session() as session:
                    older = statement
                    batch: list[Photo] = []
                    if last is not None:
                        # Separate seeks let the capture index skip both newer dates and
                        # lower IDs, including long runs with the same timestamp.
                        tied = statement.where(Photo.capture == last.capture, Photo.id > last.id)
                        batch.extend(session.scalars(tied.limit(50)))
                        older = statement.where(Photo.capture < last.capture)
                    if len(batch) < 50:
                        batch.extend(session.scalars(older.limit(50 - len(batch))))
                yield from batch
                if len(batch) < 50:
                    return
                last = batch[-1]

        return total, pages()

    def page(
        self,
        offset: int = 0,
        limit: int = 200,
        query: str = "",
        favorites: bool = False,
        sort: str = "capture",
        person_id: int | None = None,
        filters: SearchFilters | None = None,
        ranked_ids: tuple[int, ...] | None = None,
    ) -> list[Photo]:
        """Return one bounded page of records using the current query and ordering."""
        statement = select(Photo)
        if query:
            statement = statement.where(Photo.filename.contains(query, autoescape=True))
        if favorites:
            statement = statement.where(Photo.favorite.is_(True))
        if person_id is not None:
            statement = statement.where(self.person_clause(person_id))
        statement = self.filter_statement(statement, filters)
        if ranked_ids is not None:
            statement = statement.where(Photo.id.in_(ranked_ids))
        ordering: dict[str, UnaryExpression[Any]] = {
            "capture": Photo.capture.desc(),
            "filename": Photo.filename.asc(),
            "imported": Photo.imported.desc(),
            "size": Photo.size.desc(),
        }
        order = (
            case({pid: i for i, pid in enumerate(ranked_ids)}, value=Photo.id)
            if ranked_ids
            else ordering[sort]
        )
        with self.session() as session:
            return list(
                session.scalars(statement.order_by(order, Photo.id).offset(offset).limit(limit))
            )

    def count(
        self,
        query: str = "",
        favorites: bool = False,
        person_id: int | None = None,
        filters: SearchFilters | None = None,
        ranked_ids: tuple[int, ...] | None = None,
    ) -> int:
        """Count records matching the authoritative catalog constraints."""
        statement = select(func.count()).select_from(Photo)
        if query:
            statement = statement.where(Photo.filename.contains(query, autoescape=True))
        if favorites:
            statement = statement.where(Photo.favorite.is_(True))
        if person_id is not None:
            statement = statement.where(self.person_clause(person_id))
        statement = self.filter_statement(statement, filters)
        if ranked_ids is not None:
            statement = statement.where(Photo.id.in_(ranked_ids))
        with self.session() as session:
            return int(session.scalar(statement) or 0)

    def filter_statement[*Columns](
        self, statement: Select[*Columns], filters: SearchFilters | None
    ) -> Select[*Columns]:
        """Compose visibility and structured metadata constraints onto a typed SQL query."""
        if filters is not None and filters.in_trash:
            statement = statement.where(recoverable_trash())
        else:
            statement = statement.where(visible_photo())
        if filters is None:
            return statement
        filters.validate()
        if filters.videos_only:
            statement = statement.where(Photo.is_video.is_(True))
        if caption := filters.caption.strip().casefold():
            statement = statement.where(
                Photo.is_video.is_(False),
                select(PhotoCaption.photo_id)
                .where(
                    PhotoCaption.photo_id == Photo.id,
                    current_caption(),
                    func.instr(PhotoCaption.search_text, caption) > 0,
                )
                .exists(),
            )
        if ocr_text := " ".join(filters.ocr_text.casefold().split()):
            statement = statement.where(
                Photo.is_video.is_(False),
                select(PhotoOCR.photo_id)
                .where(
                    PhotoOCR.photo_id == Photo.id,
                    PhotoOCR.source_checksum == Photo.checksum,
                    func.instr(PhotoOCR.search_text, ocr_text) > 0,
                )
                .exists(),
            )
        if filters.documents_only or filters.ocr_candidates:
            document_tag = (
                select(PhotoTag.status)
                .join(Tag)
                .where(PhotoTag.photo_id == Photo.id, Tag.key == "document")
                .scalar_subquery()
            )
            likely_document = (
                select(ImageEmbedding.photo_id)
                .where(
                    ImageEmbedding.photo_id == Photo.id,
                    ImageEmbedding.source_checksum == Photo.checksum,
                    ImageEmbedding.is_document.is_(True),
                    ImageEmbedding.tag_signature != "",
                )
                .exists()
            )
            document: ColumnElement[bool] = (document_tag == "accepted") | (
                (func.coalesce(document_tag, "") != "rejected") & likely_document
            )
            if filters.ocr_candidates and not filters.documents_only:
                filename = func.replace(
                    func.replace(func.replace(func.lower(Photo.filename), " ", ""), "_", ""),
                    "-",
                    "",
                )
                path = func.replace(
                    func.replace(func.replace(func.lower(Photo.path), " ", ""), "_", ""), "-", ""
                )
                document = or_(
                    document,
                    filename.startswith("screenshot"),
                    filename.startswith("screencapture"),
                    filename.startswith("spectacle"),
                    path.contains("/screenshots/"),
                    path.contains("/screencaptures/"),
                )
            statement = statement.where(Photo.is_video.is_(False), document)
        if filters.capture_prefix is not None:
            statement = statement.where(
                Photo.capture.startswith(filters.capture_prefix, autoescape=True)
                if filters.capture_prefix
                else Photo.capture == ""
            )
        if filters.checksum:
            statement = statement.where(Photo.checksum == filters.checksum)
        if filters.place_id is not None:
            statement = statement.where(
                func.pidx_place(Photo.latitude, Photo.longitude) == filters.place_id
            )
        if filters.geo_bounds is not None:
            south, west, north, east = filters.geo_bounds
            statement = statement.where(
                Photo.latitude.between(south, north),
                (
                    Photo.longitude.between(west, east)
                    if west <= east
                    else or_(Photo.longitude >= west, Photo.longitude <= east)
                ),
            )
        if filters.similar_group is not None:
            with self.session() as session:
                active = session.get(Setting, "similarity_run")
                run_id = json.loads(active.value) if active else ""
            leader, leader_photo = aliased(SimilarMember), aliased(Photo)
            valid_leader = (
                select(leader.photo_id)
                .join(leader_photo, leader.photo_id == leader_photo.id)
                .where(
                    leader.run_id == run_id,
                    leader.photo_id == filters.similar_group,
                    leader.source_checksum == leader_photo.checksum,
                    leader_photo.missing.is_(False),
                    leader_photo.trashed.is_(False),
                )
            )
            statement = statement.where(
                select(SimilarMember.photo_id)
                .where(
                    SimilarMember.run_id == run_id,
                    SimilarMember.leader_id.in_(valid_leader),
                    SimilarMember.photo_id == Photo.id,
                    SimilarMember.source_checksum == Photo.checksum,
                )
                .exists()
            )
        if filters.favorites:
            statement = statement.where(Photo.favorite.is_(True))
        if filters.person.strip():
            ids = select(Person.id).where(
                Person.name.collate("NOCASE") == filters.person.strip(),
                Person.merged_into.is_(None),
            )
            statement = statement.where(
                select(Face.id)
                .where(
                    Face.photo_id == Photo.id,
                    Face.person_id.in_(ids),
                    Face.active.is_(True),
                    Face.source_checksum == Photo.checksum,
                    Face.ignored.is_(False),
                    Face.person_id.in_(supported_people(self.minimum_faces())),
                )
                .exists()
            )
        if filters.after or filters.before:
            statement = statement.where(Photo.capture != "")
        if filters.after:
            statement = statement.where(
                Photo.capture >= filters.after.replace("-", ":") + " 00:00:00"
            )
        if filters.before:
            statement = statement.where(
                Photo.capture <= filters.before.replace("-", ":") + " 23:59:59"
            )
        for name in filters.tags:
            statement = statement.where(
                select(PhotoTag.photo_id)
                .join(Tag)
                .where(
                    PhotoTag.photo_id == Photo.id,
                    PhotoTag.status == "accepted",
                    Tag.key == name.strip().casefold(),
                )
                .exists()
            )
        if filters.autotag_id is not None:
            statement = statement.where(
                select(PhotoTag.photo_id)
                .where(
                    PhotoTag.photo_id == Photo.id,
                    PhotoTag.tag_id == filters.autotag_id,
                    current_autotag(),
                )
                .exists()
            )
        if filters.album.strip():
            statement = statement.where(
                select(AlbumMember.photo_id)
                .join(Album)
                .where(
                    AlbumMember.photo_id == Photo.id, Album.key == filters.album.strip().casefold()
                )
                .exists()
            )
        if filters.camera.strip():
            camera = func.printf(
                "%s %s",
                func.json_extract(Photo.metadata_json, "$.Make"),
                func.json_extract(Photo.metadata_json, "$.Model"),
            )
            statement = statement.where(
                func.lower(camera).contains(filters.camera.strip().lower(), autoescape=True)
            )
        return statement

    def person_clause(self, person_id: int) -> Exists:
        """Match current supported face assignments for the selected identity."""
        return (
            select(Face.id)
            .where(
                Face.photo_id == Photo.id,
                Face.person_id == person_id,
                Face.person_id.in_(supported_people(self.minimum_faces())),
                Face.source_checksum == Photo.checksum,
                Face.active.is_(True),
                Face.ignored.is_(False),
            )
            .exists()
        )

    def minimum_faces(self) -> int:
        """Read the current minimum support threshold without mutating manual ignores."""
        with self.session() as session:
            setting = session.get(Setting, "faces")
            value = json.loads(setting.value).get("minimum_faces", 3) if setting else 3
            return value if type(value) is int and 1 <= value <= 10000 else 3

    def folders(self) -> list[str]:
        """Return saved library roots selected for indexing and monitoring."""
        with self.session() as session:
            return list(session.scalars(select(Folder.path)))

    def favorite(self, photo_id: int) -> bool:
        """Toggle the catalog favorite state without changing original metadata."""
        with self.session.begin() as session:
            photo = session.get(Photo, photo_id)
            if photo is None:
                raise ValueError("Photo no longer exists")
            photo.favorite = not photo.favorite
            return photo.favorite
