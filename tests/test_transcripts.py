"""Exercise local transcript parsing, persistence, and visibility using synthetic data."""

import json
import threading
from collections.abc import Callable
from pathlib import Path

from sqlalchemy import inspect

from focal.ai.whisper import SpeechSegment, read_whisper_segments
from focal.database.migrate import REVISION
from focal.database.store import Photo, Store
from focal.services.transcripts import TranscriptService


def test_whisper_json_offsets_and_empty_segments(tmp_path: Path) -> None:
    """Use Whisper's millisecond offsets and skip whitespace-only lines."""
    # Arrange
    output = tmp_path / "transcript.json"
    output.write_text(
        json.dumps(
            {
                "transcription": [
                    {"offsets": {"from": 1500, "to": 2200}, "text": " Hello there. "},
                    {"offsets": {"from": 0, "to": 500}, "text": " "},
                ]
            }
        )
    )

    # Act
    lines = read_whisper_segments(output)

    # Assert
    assert lines == [SpeechSegment(1500, 2200, "Hello there.")]


def test_transcript_migration_search_and_cancelled_replacement(tmp_path: Path) -> None:
    """Migrate a video catalog, publish complete lines, and preserve them if reruns cancel."""
    # Arrange
    catalog = tmp_path / "catalog"
    old_store = Store(catalog)
    video = tmp_path / "video.mp4"
    video.write_bytes(b"local clip")
    stat = video.stat()
    with old_store.session.begin() as session:
        photo = Photo(
            path=str(video),
            folder=str(tmp_path),
            filename=video.name,
            size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            width=32,
            height=24,
            checksum="original",
            thumbnail="",
            is_video=True,
        )
        session.add(photo)
        session.flush()
        photo_id = photo.id
    with old_store.engine.begin() as connection:
        connection.exec_driver_sql("DROP TABLE video_speech_segments")
        connection.exec_driver_sql("DROP TABLE video_transcripts")
        connection.exec_driver_sql("UPDATE alembic_version SET version_num='0011_media_documents'")
    old_store.engine.dispose()
    model = tmp_path / "model.bin"
    model.write_bytes(b"first model")
    cancel = threading.Event()
    calls: list[Path] = []

    def provider(
        path: Path, weights: Path, token: threading.Event, progress: Callable[[str], None]
    ) -> list[SpeechSegment]:
        """Return fixed speech, cancelling after inference for a replacement model."""
        calls.append(path)
        if weights.read_bytes() != b"first model":
            token.set()
        return [SpeechSegment(1200, 2300, "Straße 100%"), SpeechSegment(2500, 3200, "Keep this")]

    # Act
    store = Store(catalog)
    service = TranscriptService(store, provider)
    count = service.transcribe(photo_id, model, cancel, lambda _: None)
    cached_count = service.transcribe(photo_id, model, cancel, lambda _: None)
    matches = service.lines("STRASSE 100%", None)
    with store.engine.connect() as connection:
        revision = connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar()

    # Assert
    assert revision == REVISION
    assert inspect(store.engine).has_table("video_speech_segments")
    assert count == cached_count == 2 and calls == [video]
    assert [(line.photo_id, line.start_ms, line.text) for line in matches] == [
        (photo_id, 1200, "Straße 100%")
    ]

    # Act
    model.write_bytes(b"different model")
    cancelled_count = service.transcribe(photo_id, model, cancel, lambda _: None)
    retained = service.lines("", photo_id)
    with store.session.begin() as session:
        photo = session.get_one(Photo, photo_id)
        photo.trashed = True
    hidden = service.lines("", None)
    with store.session.begin() as session:
        photo = session.get_one(Photo, photo_id)
        photo.trashed = False
        photo.checksum = "new video version"
    obsolete = service.lines("", None)

    # Assert
    assert cancelled_count is None and cancel.is_set()
    assert [line.text for line in retained] == ["Straße 100%", "Keep this"]
    assert hidden == obsolete == []
    assert video.read_bytes() == b"local clip"
