"""Provide migrate operations for the local photo catalog."""

from __future__ import annotations

from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import Boolean, Column, Float, Integer, inspect
from sqlalchemy.engine import Engine

from focal.database.store import Base

REVISION = "0014_photo_ocr"


def upgrade_database(engine: Engine) -> None:
    """Embedded, restart-safe Alembic revisions, including in installed wheels."""
    with engine.begin() as connection:
        context = MigrationContext.configure(connection)
        revision = context.get_current_revision()
        if revision == REVISION:
            return
        if revision not in (
            None,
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
        ):
            raise RuntimeError(f"Unsupported database revision: {revision}")
        operations = Operations(context)
        if revision is None:
            for table in Base.metadata.sorted_tables:
                table.create(connection, checkfirst=True)
            operations.execute(
                "CREATE TABLE IF NOT EXISTS alembic_version "
                "(version_num VARCHAR(32) NOT NULL PRIMARY KEY)"
            )
            operations.execute("INSERT INTO alembic_version VALUES ('0001_foundation')")
        # Idempotent DDL permits recovery if SQLite commits DDL before the revision stamp.
        for column in ("capture", "filename", "imported", "size"):
            direction = "ASC" if column == "filename" else "DESC"
            operations.execute(
                f"CREATE INDEX IF NOT EXISTS ix_photos_browse_{column} "
                f"ON photos (missing, {column} {direction}, id)"
            )
        operations.execute(
            "CREATE INDEX IF NOT EXISTS ix_photos_favorites ON photos (missing, favorite)"
        )
        # Create only the new phase-2 tables when upgrading a pre-face catalog.
        for table in Base.metadata.sorted_tables:
            if table.name in {"people", "faces", "face_rejections", "face_runs", "settings"}:
                table.create(connection, checkfirst=True)
        for table in Base.metadata.sorted_tables:
            if table.name in {"image_embeddings", "tags", "photo_tags", "albums", "album_members"}:
                table.create(connection, checkfirst=True)
        columns = {column["name"] for column in inspect(connection).get_columns("photos")}
        for new_column in (
            Column("trashed", Boolean, nullable=False, server_default="0"),
            Column("trash_emptied", Boolean, nullable=False, server_default="0"),
            Column("latitude", Float, nullable=True),
            Column("longitude", Float, nullable=True),
            Column("metadata_version", Integer, nullable=False, server_default="0"),
            Column("is_video", Boolean, nullable=False, server_default="0"),
        ):
            if new_column.name not in columns:
                operations.add_column("photos", new_column)
        for table in Base.metadata.sorted_tables:
            if table.name in {
                "perceptual_hashes",
                "similarity_runs",
                "similar_members",
                "background_jobs",
            }:
                table.create(connection, checkfirst=True)
        operations.execute(
            "CREATE INDEX IF NOT EXISTS ix_photos_visibility_capture ON photos (trashed,missing,capture DESC,id)"
        )
        # Preserve legacy values in place without maintaining an unused index.
        operations.execute("DROP INDEX IF EXISTS ix_photos_release_rating")
        if "hidden" not in {column["name"] for column in inspect(connection).get_columns("people")}:
            operations.add_column(
                "people", Column("hidden", Boolean, nullable=False, server_default="0")
            )
        if "cover_pose" not in {
            column["name"] for column in inspect(connection).get_columns("faces")
        }:
            operations.add_column("faces", Column("cover_pose", Integer, nullable=True))
        if "is_document" not in {
            column["name"] for column in inspect(connection).get_columns("image_embeddings")
        }:
            operations.add_column("image_embeddings", Column("is_document", Boolean, nullable=True))
        operations.execute(
            "CREATE INDEX IF NOT EXISTS ix_photos_media_capture "
            "ON photos (is_video, trashed, missing, capture DESC, id)"
        )
        for table in Base.metadata.sorted_tables:
            if table.name in {
                "video_transcripts",
                "video_speech_segments",
                "photo_captions",
                "photo_ocr",
            }:
                table.create(connection, checkfirst=True)
        operations.execute(f"UPDATE alembic_version SET version_num='{REVISION}'")
