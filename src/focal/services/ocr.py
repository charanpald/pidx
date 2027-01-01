"""Index current OCR results in short transactions for local text search."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from sqlalchemy import select

from focal.ai.ocr import OCR_TEXT_LIMIT, TesseractOCR
from focal.core.search import SearchFilters
from focal.database.store import Photo, PhotoOCR, Store, visible_photo


class OCRProvider(Protocol):
    """Describe versioned local text recognition for an original image."""

    model_fingerprint: str

    def recognize(self, path: Path, cancel: threading.Event) -> str:
        """Read the image without modifying it, raising on failure or cancellation."""
        ...


@dataclass(frozen=True)
class OCRBatchResult:
    """Summarize completed OCR work, cached results, and retryable errors."""

    indexed: int = 0
    reused: int = 0
    failed: int = 0
    cancelled: bool = False


class OCRService:
    """Recognize text on demand without holding a catalog session during inference."""

    def __init__(
        self,
        store: Store,
        provider_factory: Callable[[threading.Event], OCRProvider] = TesseractOCR,
    ) -> None:
        """Share a catalog and a local OCR provider factory across single and batch workflows."""
        self.store = store
        self.provider_factory = provider_factory

    def saved_text(self, photo_id: int) -> str | None:
        """Read current recognized text, returning None if this image has no result."""
        with self.store.session() as session:
            return session.scalar(
                select(PhotoOCR.text)
                .join(Photo)
                .where(
                    Photo.id == photo_id,
                    PhotoOCR.source_checksum == Photo.checksum,
                    visible_photo(),
                )
            )

    def recognize_photo(self, photo_id: int, cancel: threading.Event) -> str | None:
        """Recognize a still image and commit its text, or return None on cancellation."""
        with self.store.session() as session:
            photo = session.scalar(
                select(Photo).where(
                    Photo.id == photo_id, Photo.is_video.is_(False), visible_photo()
                )
            )
        if photo is None:
            raise OSError("This still image is no longer available for text recognition.")
        try:
            text, _ = self._index_photo(photo, self.provider_factory(cancel), cancel)
            return text
        except CancelledError:
            return None

    def index_documents(
        self, cancel: threading.Event, progress: Callable[[str], None]
    ) -> OCRBatchResult:
        """Index the current Documents and screenshots in bounded, resumable pages."""
        indexed = reused = failed = 0
        try:
            total, photos = self.store.photos_for_ai(SearchFilters(ocr_candidates=True))
            if not total:
                return OCRBatchResult()
            provider = self.provider_factory(cancel)
            for position, photo in enumerate(photos, start=1):
                if cancel.is_set():
                    raise CancelledError
                progress(f"Recognizing text · {position:,} of {total:,}")
                try:
                    _, cached = self._index_photo(photo, provider, cancel)
                except (OSError, ValueError):
                    failed += 1
                else:
                    reused += int(cached)
                    indexed += int(not cached)
        except CancelledError:
            return OCRBatchResult(indexed, reused, failed, cancelled=True)
        return OCRBatchResult(indexed, reused, failed, cancelled=cancel.is_set())

    def _index_photo(
        self, photo: Photo, provider: OCRProvider, cancel: threading.Event
    ) -> tuple[str, bool]:
        """Return current text and whether it came from an existing versioned result."""
        if cancel.is_set():
            raise CancelledError
        with self.store.session() as session:
            cached = session.get(PhotoOCR, photo.id)
            if cached is not None and (cached.source_checksum, cached.model_fingerprint) == (
                photo.checksum,
                provider.model_fingerprint,
            ):
                return cached.text, True
        path = Path(photo.path)
        before = path.stat()
        if (before.st_size, before.st_mtime_ns) != (photo.size, photo.mtime_ns):
            raise OSError("This image changed. Rescan its folder before recognizing text.")
        text = provider.recognize(path, cancel)[:OCR_TEXT_LIMIT].strip()
        if cancel.is_set():
            raise CancelledError
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise OSError("This image changed during text recognition.")
        with self.store.session.begin() as session:
            session.connection().exec_driver_sql("BEGIN IMMEDIATE")
            if cancel.is_set():
                raise CancelledError
            current = session.scalar(
                select(Photo.id).where(
                    Photo.id == photo.id,
                    Photo.checksum == photo.checksum,
                    Photo.path == photo.path,
                    Photo.is_video.is_(False),
                    visible_photo(),
                )
            )
            if current is None:
                raise OSError("This image became unavailable or changed during recognition.")
            session.merge(
                PhotoOCR(
                    photo_id=photo.id,
                    source_checksum=photo.checksum,
                    model_fingerprint=provider.model_fingerprint,
                    text=text,
                    search_text=" ".join(text.casefold().split()),
                )
            )
        return text, False
