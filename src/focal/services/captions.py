"""Review, generate, and persist private catalog captions for still images."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps
from sqlalchemy import select
from sqlalchemy.orm import Session

from focal.ai.captioning import generate_blip_caption
from focal.ai.model_catalog import BLIP_CAPTION, CheckpointManager
from focal.core.images import MAX_DECODE_BYTES
from focal.database.store import Photo, PhotoCaption, Store, current_caption, visible_photo

CAPTION_LIMIT = 2000


def caption_checkpoint(store: Store) -> CheckpointManager:
    """Find the managed caption model beside pidx's other local weights."""
    return CheckpointManager(Path(str(store.engine.url.database)).parent / "models", BLIP_CAPTION)


@dataclass(frozen=True)
class Caption:
    """Carry reviewed text and the original AI model when it contributed a draft."""

    text: str
    model_fingerprint: str | None = None
    edited: bool = False


class CaptionService:
    """Keep inference out of the catalog transaction and drafts out of search until saved."""

    def __init__(
        self,
        store: Store,
        manager: CheckpointManager | None = None,
        generate: Callable[[Image.Image, Path, threading.Event], str] = generate_blip_caption,
    ) -> None:
        """Bind local catalog storage and the replaceable caption inference adapter."""
        self.store = store
        self.manager = manager or caption_checkpoint(store)
        self.generate = generate

    def _photo(self, session: Session, photo_id: int) -> Photo:
        """Return a currently available still image or raise a catalog availability error."""
        photo = session.scalar(
            select(Photo).where(Photo.id == photo_id, Photo.is_video.is_(False), visible_photo())
        )
        if photo is None:
            raise OSError("This photo is no longer available for captioning.")
        return photo

    def _saved(self, session: Session, photo_id: int) -> Caption | None:
        """Read the caption visible for the selected photo version within this session."""
        row = session.scalar(
            select(PhotoCaption)
            .join(Photo)
            .where(PhotoCaption.photo_id == photo_id, current_caption())
        )
        if row is None:
            return None
        return Caption(
            row.text,
            row.model_fingerprint,
            row.model_fingerprint is not None and row.source_checksum is None,
        )

    def load(self, photo_id: int) -> tuple[str, Caption | None]:
        """Return the original checksum and reviewed caption for an editor snapshot."""
        with self.store.session() as session:
            photo = self._photo(session, photo_id)
            return photo.checksum, self._saved(session, photo_id)

    def draft(
        self, photo_id: int, checksum: str, cancel: threading.Event, progress: Callable[[str], None]
    ) -> Caption | None:
        """Generate a version-bound draft from a readable original without catalog writes."""
        try:
            with self.store.session() as session:
                photo = self._photo(session, photo_id)
            if photo.checksum != checksum:
                raise OSError("This photo changed. Reopen its caption editor.")
            progress("Verifying local BLIP files…")
            checkpoint = self.manager.inspect(cancel)
            if checkpoint is None:
                raise OSError("Install or repair BLIP Base in Settings → AI Models.")
            path = Path(photo.path)
            before = path.stat()
            if (before.st_size, before.st_mtime_ns) != (photo.size, photo.mtime_ns):
                raise OSError("This photo changed. Rescan its folder before generating a caption.")
            with Image.open(path) as source:
                if source.width * source.height * 4 > MAX_DECODE_BYTES:
                    raise OSError("Image exceeds the 512 MiB decode limit.")
                source.draft("RGB", (768, 768))
                image = ImageOps.exif_transpose(source)
                image.thumbnail((768, 768))
                with image.convert("RGB") as rgb:
                    progress("Generating a caption on this device…")
                    text = self.generate(rgb, checkpoint.parent, cancel).strip()
            if cancel.is_set():
                return None
            after = path.stat()
            with self.store.session() as session:
                current = self._photo(session, photo_id)
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or (
                    current.path,
                    current.checksum,
                ) != (photo.path, checksum):
                    raise OSError("This photo changed during caption generation.")
            if not text:
                raise ValueError("BLIP did not produce a caption for this photo.")
            return Caption(text[:CAPTION_LIMIT], f"blip-caption-v1:{self.manager.artifact.sha256}")
        except CancelledError:
            return None

    def save(
        self, photo_id: int, checksum: str, previous: Caption | None, caption: Caption
    ) -> None:
        """Save a reviewed caption or remove empty text, rejecting stale edits."""
        text = caption.text.strip()
        if len(text) > CAPTION_LIMIT:
            raise ValueError(f"Keep the caption to {CAPTION_LIMIT:,} characters or fewer.")
        with self.store.session.begin() as session:
            session.connection().exec_driver_sql("BEGIN IMMEDIATE")
            photo = self._photo(session, photo_id)
            if photo.checksum != checksum or self._saved(session, photo_id) != previous:
                raise OSError(
                    "The photo or caption changed. Reopen the caption editor before saving."
                )
            if text:
                session.merge(
                    PhotoCaption(
                        photo_id=photo_id,
                        text=text,
                        search_text=text.casefold(),
                        source_checksum=(
                            checksum if caption.model_fingerprint and not caption.edited else None
                        ),
                        model_fingerprint=caption.model_fingerprint,
                    )
                )
            elif (row := session.get(PhotoCaption, photo_id)) is not None:
                session.delete(row)
