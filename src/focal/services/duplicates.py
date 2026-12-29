"""Exact copies and conservative leader-based perceptual similarity groups."""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Callable

from PIL import Image, ImageOps
from sqlalchemy import and_, delete, func, select
from sqlalchemy.orm import aliased

from focal.ai.vector_index import check_cancel
from focal.core.search import SearchFilters
from focal.database.store import PerceptualHash, Photo, Setting, SimilarityRun, SimilarMember, Store
from focal.services.library import Collection


def dhash(image: Image.Image) -> int:
    """Compute a 64-bit difference hash from a normalized grayscale preview."""
    pixels = list(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes())
    value = 0
    for row in range(8):
        for column in range(8):
            value = (value << 1) | int(pixels[row * 9 + column] > pixels[row * 9 + column + 1])
    return value


class HashTree:
    """BK tree of cluster representatives; avoids a full all-pairs matrix."""

    def __init__(self) -> None:
        """Start an empty BK tree of perceptual-hash representatives."""
        self.root: tuple[int, int, dict] | None = None

    def nearest(self, value: int, radius: int) -> tuple[int, int] | None:
        """Find the closest representative within the requested Hamming radius."""
        if self.root is None:
            return None
        stack = [self.root]
        best = None
        while stack:
            stored, photo_id, children = stack.pop()
            distance = (value ^ stored).bit_count()
            if distance <= radius and (best is None or (distance, photo_id) < best):
                best = distance, photo_id
            stack.extend(
                node
                for edge, node in children.items()
                if distance - radius <= edge <= distance + radius
            )
        return best

    def add(self, value: int, photo_id: int) -> None:
        """Add the requested entry without changing existing protected catalog decisions."""
        node: tuple[int, int, dict] = (value, photo_id, {})
        if self.root is None:
            self.root = node
            return
        current = self.root
        while True:
            edge = (value ^ current[0]).bit_count()
            if edge not in current[2]:
                current[2][edge] = node
                return
            current = current[2][edge]


class DuplicateService:
    """Find exact copies and publish conservative perceptual-similarity groups."""

    def __init__(self, store: Store) -> None:
        """Bind cached fingerprinting and atomic similarity publication to the catalog."""
        self.store = store

    def exact(self, offset: int = 0, limit: int = 100) -> list[Collection]:
        """Page groups whose current visible files share identical SHA-256 checksums."""
        statement = (
            select(Photo.checksum, func.count(Photo.id))
            .where(Photo.missing.is_(False), Photo.trashed.is_(False))
            .group_by(Photo.checksum)
            .having(func.count(Photo.id) > 1)
            .order_by(func.count(Photo.id).desc(), Photo.checksum)
            .offset(offset)
            .limit(limit)
        )
        with self.store.session() as session:
            return [
                Collection(
                    checksum,
                    f"Exact copies · {checksum[:10]}",
                    count,
                    SearchFilters(checksum=checksum),
                )
                for checksum, count in session.execute(statement)
            ]

    def similar(self, offset: int = 0, limit: int = 100) -> list[Collection]:
        """Page completed perceptual groups whose members and representatives remain current."""
        with self.store.session() as session:
            setting = session.get(Setting, "similarity_run")
            if setting is None:
                return []
            run_id = json.loads(setting.value)
            # Exclude stale groups whose representative changed or disappeared.
            representative, source = aliased(SimilarMember), aliased(Photo)
            statement = (
                select(SimilarMember.leader_id, source.filename, func.count(Photo.id))
                .join(Photo, Photo.id == SimilarMember.photo_id)
                .join(
                    representative,
                    and_(
                        representative.run_id == SimilarMember.run_id,
                        representative.photo_id == SimilarMember.leader_id,
                    ),
                )
                .join(source, source.id == representative.photo_id)
                .where(
                    SimilarMember.run_id == run_id,
                    representative.source_checksum == source.checksum,
                    source.missing.is_(False),
                    source.trashed.is_(False),
                    SimilarMember.source_checksum == Photo.checksum,
                    Photo.missing.is_(False),
                    Photo.trashed.is_(False),
                )
                .group_by(SimilarMember.leader_id, source.filename)
                .having(func.count(Photo.id) > 1)
                .order_by(func.count(Photo.id).desc(), SimilarMember.leader_id)
                .offset(offset)
                .limit(limit)
            )
            return [
                Collection(
                    str(leader_id),
                    f"Similar to {filename}",
                    count,
                    SearchFilters(similar_group=leader_id),
                )
                for leader_id, filename, count in session.execute(statement)
            ]

    def index(
        self,
        distance: int,
        cancel: threading.Event,
        progress: Callable[[str], None] = lambda _: None,
    ) -> tuple[int, int]:
        """Cache current dHashes and publish conservative representative-based similarity groups.

        Return ``(indexed, errors)``. Only a completed generation replaces visible results;
        cancellation retains the previous generation and reusable per-photo fingerprints.
        """
        if type(distance) is not int or not 0 <= distance <= 16:
            raise ValueError("Perceptual distance must be between 0 and 16")
        run_id = uuid.uuid4().hex
        with self.store.session.begin() as session:
            session.add(SimilarityRun(id=run_id, distance=distance, complete=False))
        tree = HashTree()
        count = errors = last_id = 0
        published = False
        try:
            while True:
                check_cancel(cancel)
                with self.store.session() as session:
                    photos = list(
                        session.scalars(
                            select(Photo)
                            .where(
                                Photo.id > last_id,
                                Photo.is_video.is_(False),
                                Photo.missing.is_(False),
                                Photo.trashed.is_(False),
                            )
                            .order_by(Photo.id)
                            .limit(100)
                        )
                    )
                if not photos:
                    break
                for photo in photos:
                    check_cancel(cancel)
                    last_id = photo.id
                    try:
                        with self.store.session() as session:
                            cached = session.get(PerceptualHash, photo.id)
                            value = (
                                int(cached.value, 16)
                                if cached
                                and cached.source_checksum == photo.checksum
                                and cached.algorithm == "dhash-v1"
                                else None
                            )
                        if value is None:
                            try:
                                image = Image.open(photo.thumbnail)
                            except OSError:
                                image = Image.open(photo.path)
                            with image:
                                image.draft("RGB", (512, 512))
                                value = dhash(ImageOps.exif_transpose(image))
                        closest = tree.nearest(value, distance)
                        if closest is None:
                            leader, difference = photo.id, 0
                            tree.add(value, photo.id)
                        else:
                            difference, leader = closest
                        with self.store.session.begin() as session:
                            current = session.get(Photo, photo.id)
                            if (
                                current is None
                                or current.checksum != photo.checksum
                                or current.missing
                                or current.trashed
                            ):
                                continue
                            session.merge(
                                PerceptualHash(
                                    photo_id=photo.id,
                                    source_checksum=photo.checksum,
                                    value=f"{value:016x}",
                                    algorithm="dhash-v1",
                                )
                            )
                            session.add(
                                SimilarMember(
                                    run_id=run_id,
                                    photo_id=photo.id,
                                    leader_id=leader,
                                    source_checksum=photo.checksum,
                                    distance=difference,
                                )
                            )
                        count += 1
                        progress(
                            f"Similar images: {count} checked · {errors} errors · {photo.filename}"
                        )
                    except (OSError, ValueError, Image.DecompressionBombError):
                        errors += 1
                        import logging

                        logging.getLogger(__name__).exception("Cannot hash %s", photo.path)
            check_cancel(cancel)
            with self.store.session.begin() as session:
                run = session.get(SimilarityRun, run_id)
                if run is not None:
                    run.complete = True
                session.merge(Setting(key="similarity_run", value=json.dumps(run_id)))
                session.execute(delete(SimilarMember).where(SimilarMember.run_id != run_id))
                session.execute(delete(SimilarityRun).where(SimilarityRun.id != run_id))
            published = True
            return count, errors
        finally:
            if not published:
                with self.store.session.begin() as session:
                    session.execute(delete(SimilarMember).where(SimilarMember.run_id == run_id))
                    session.execute(delete(SimilarityRun).where(SimilarityRun.id == run_id))
