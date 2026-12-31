"""Publish and search local Whisper transcripts for available video versions."""

import hashlib
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import delete, func, insert, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from focal.ai.whisper import SpeechSegment, transcribe_video
from focal.database.store import Photo, Store, VideoSpeechSegment, VideoTranscript, visible_photo


@dataclass(frozen=True)
class TranscriptLine:
    """A searchable transcript line and the video position to open for it."""

    photo_id: int
    filename: str
    start_ms: int
    text: str


def transcript_time(start_ms: int) -> str:
    """Format a source-relative millisecond position for a transcript reader."""
    minutes, seconds = divmod(start_ms // 1000, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


class TranscriptService:
    """Own current-video transcript storage and a replaceable local inference adapter."""

    def __init__(
        self,
        store: Store,
        provider: Callable[
            [Path, Path, threading.Event, Callable[[str], None]], list[SpeechSegment] | None
        ] = transcribe_video,
    ) -> None:
        """Bind the local catalog and Whisper worker without loading model weights."""
        self.store = store
        self.provider = provider

    def transcribe(
        self, photo_id: int, model: Path, cancel: threading.Event, progress: Callable[[str], None]
    ) -> int | None:
        """Save a complete version atomically, returning the line count or None on cancellation."""
        with self.store.session() as session:
            photo = session.scalar(
                select(Photo).where(Photo.id == photo_id, Photo.is_video.is_(True), visible_photo())
            )
        if photo is None:
            raise OSError("The video is no longer available in the catalog.")
        video = Path(photo.path)
        self._check_original(video, photo)
        model = model.resolve()
        progress("Checking the local Whisper model…")
        with model.open("rb") as weights:
            model_fingerprint = (
                "whisper-cli-v1:" + hashlib.file_digest(weights, "sha256").hexdigest()
            )
        if cancel.is_set():
            return None
        with self.store.session() as session:
            cached = session.get(VideoTranscript, photo_id)
            if (
                cached is not None
                and cached.source_checksum == photo.checksum
                and cached.model_fingerprint == model_fingerprint
            ):
                return session.scalar(
                    select(func.count())
                    .select_from(VideoSpeechSegment)
                    .where(VideoSpeechSegment.photo_id == photo_id)
                )
        segments = self.provider(video, model, cancel, progress)
        if segments is None or cancel.is_set():
            return None
        self._check_original(video, photo)
        with self.store.session.begin() as session:
            session.connection().exec_driver_sql("BEGIN IMMEDIATE")
            if cancel.is_set():
                return None
            current = session.scalar(
                select(Photo.id).where(
                    Photo.id == photo_id,
                    Photo.checksum == photo.checksum,
                    Photo.is_video.is_(True),
                    visible_photo(),
                )
            )
            if current is None:
                raise OSError("The video changed before its transcript could be saved.")
            transcript = sqlite_insert(VideoTranscript).values(
                photo_id=photo_id,
                source_checksum=photo.checksum,
                model_fingerprint=model_fingerprint,
            )
            session.execute(
                transcript.on_conflict_do_update(
                    index_elements=[VideoTranscript.photo_id],
                    set_={
                        "source_checksum": photo.checksum,
                        "model_fingerprint": model_fingerprint,
                    },
                )
            )
            session.execute(
                delete(VideoSpeechSegment).where(VideoSpeechSegment.photo_id == photo_id)
            )
            if segments:
                session.execute(
                    insert(VideoSpeechSegment),
                    [
                        {
                            "photo_id": photo_id,
                            "ordinal": ordinal,
                            "start_ms": segment.start_ms,
                            "end_ms": segment.end_ms,
                            "text": segment.text,
                            "search_text": segment.text.casefold(),
                        }
                        for ordinal, segment in enumerate(segments)
                    ],
                )
        return len(segments)

    @staticmethod
    def _check_original(path: Path, photo: Photo) -> None:
        """Require the file on disk to match the scanned size and modification time."""
        stat = path.stat()
        if stat.st_size != photo.size or stat.st_mtime_ns != photo.mtime_ns:
            raise OSError("The video changed on disk. Rescan its folder before transcribing.")

    def lines(
        self, query: str, photo_id: int | None, offset: int = 0, limit: int | None = 101
    ) -> list[TranscriptLine]:
        """Read a page of current transcript lines containing a case-insensitive literal phrase."""
        statement = (
            select(Photo.id, Photo.filename, VideoSpeechSegment.start_ms, VideoSpeechSegment.text)
            .join(VideoTranscript, VideoTranscript.photo_id == Photo.id)
            .join(VideoSpeechSegment, VideoSpeechSegment.photo_id == VideoTranscript.photo_id)
            .where(
                Photo.is_video.is_(True),
                visible_photo(),
                Photo.checksum == VideoTranscript.source_checksum,
            )
            .order_by(Photo.id, VideoSpeechSegment.ordinal)
            .offset(offset)
            .limit(limit)
        )
        if photo_id is not None:
            statement = statement.where(Photo.id == photo_id)
        if query.strip():
            statement = statement.where(
                func.instr(VideoSpeechSegment.search_text, query.strip().casefold()) > 0
            )
        with self.store.session() as session:
            return [TranscriptLine(*row) for row in session.execute(statement)]
