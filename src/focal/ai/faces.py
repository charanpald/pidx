"""Transactional local face indexing and persistent, user-correctable identities."""

from __future__ import annotations

import json
import logging
import math
import threading
import uuid
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path
from time import monotonic

from PIL import Image, ImageOps
from sqlalchemy import Connection, bindparam, delete, func, literal, select, update
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import Session
from sqlalchemy.sql.elements import ColumnElement

from focal.ai.clustering import (
    CaptureContext,
    FaceRepresentative,
    FaceScorer,
    cosine,
    normalize,
    read_embedding,
)
from focal.ai.models import CoverPose, CoverPoseProvider, Detection, FaceBox, FaceProvider
from focal.database.store import (
    Face,
    FaceRejection,
    FaceRun,
    Person,
    Photo,
    Store,
    supported_people,
)

log = logging.getLogger(__name__)
FACE_COVER_WINDOW_DAYS = 90


def visible_faces() -> tuple[ColumnElement[bool], ...]:
    """Return shared visibility constraints for current face detections."""
    return (
        Face.active.is_(True),
        Face.source_checksum == Photo.checksum,
        Photo.missing.is_(False),
        Photo.trashed.is_(False),
    )


def face_box_overlap(left: FaceBox, right: FaceBox) -> float:
    """Return the intersection over union of two oriented face boxes."""
    width = min(left[2], right[2]) - max(left[0], right[0])
    height = min(left[3], right[3]) - max(left[1], right[1])
    if width <= 0 or height <= 0:
        return 0.0
    intersection = width * height
    area = (left[2] - left[0]) * (left[3] - left[1]) + (right[2] - right[0]) * (right[3] - right[1])
    return intersection / (area - intersection)


@contextmanager
def face_image(photo: Photo) -> Iterator[Image.Image]:
    """Decode an unchanged original in EXIF orientation at the detector's working size."""
    path = Path(photo.path)
    before = path.stat()
    if before.st_size != photo.size or before.st_mtime_ns != photo.mtime_ns:
        raise OSError("Photo changed; rescan folders before face indexing")
    with Image.open(path) as source:
        source.draft("RGB", (2400, 2400))  # JPEG can avoid a full-size intermediate.
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((2400, 2400))
        yield image
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise OSError("Photo changed during face inference")


@dataclass(frozen=True)
class PersonCard:
    """Present an identity, its matching count, and the path to a representative crop."""

    id: int
    name: str
    count: int
    hidden: bool = False
    example: str | None = None


@dataclass(frozen=True)
class PersonNameMatch:
    """Identify an existing named group for a user-confirmed merge."""

    id: int
    name: str
    hidden: bool


@dataclass(frozen=True)
class FaceCard:
    """Present a face detection with identity, box, and correction/review state."""

    id: int
    photo_id: int
    person_id: int | None
    name: str
    thumbnail: str
    box: tuple[float, float, float, float]
    locked: bool
    ignored: bool
    auto_ignored: bool = False


@dataclass(frozen=True)
class MergeExample:
    """Identify a current crop and its group for a side-by-side comparison."""

    face_id: int
    person_id: int
    name: str
    thumbnail: str
    capture: str = ""


@dataclass(frozen=True)
class MergeSuggestion:
    """Propose moving a possible duplicate into the preferred destination."""

    source: MergeExample
    target: MergeExample
    support: tuple[int, int] | None = None

    def other(self, person_id: int) -> MergeExample:
        """Return the candidate paired with the selected group."""
        if self.source.person_id == person_id:
            return self.target
        if self.target.person_id == person_id:
            return self.source
        raise ValueError("The suggestion does not include the selected group.")


def batch_merge_destination(person_id: int, merges: Iterable[MergeSuggestion]) -> int:
    """Prefer a named identity and reject batches that would combine distinct saved names."""
    names: dict[str, int] = {}
    for suggestion in merges:
        for example in (suggestion.target, suggestion.source):
            if example.name:
                key = example.name.casefold()
                if example.person_id == person_id or key not in names:
                    names[key] = example.person_id
    if len(names) > 1:
        raise ValueError("Groups with different saved names cannot be merged together.")
    return next(iter(names.values()), person_id)


class FaceService:
    """Index local detections and preserve user identity corrections across regrouping."""

    def __init__(self, store: Store, assets: Path | None = None) -> None:
        """Bind face corrections and private external assets to the injected catalog."""
        self.store = store
        self.assets = assets or Path(str(store.engine.url.database)).parent / "faces"

    def people(
        self,
        offset: int = 0,
        limit: int = 100,
        include_ignored: bool = False,
        *,
        by_face_count: bool = False,
    ) -> list[PersonCard]:
        """Page identities by non-ignored faces or distinct photos, with one example per group.

        Prefer current, non-ignored crops within 90 days of the group's latest eligible crop.
        Rank that window by upright frontal pose, portrait crop, confidence, size, and recency.
        """
        counted = Face.id if by_face_count else Face.photo_id.distinct()
        match_count = func.count(counted).filter(Face.ignored.is_(False), *visible_faces())
        statement = (
            select(Person.id, Person.name, match_count, Person.hidden)
            .outerjoin(Face, Face.person_id == Person.id)
            .outerjoin(Photo, Photo.id == Face.photo_id)
            .where(Person.merged_into.is_(None))
            .group_by(Person.id)
            .order_by(match_count.desc(), Person.id)
            .offset(offset)
            .limit(limit)
        )
        if include_ignored:
            statement = statement.having(
                (func.count(Face.id).filter(*visible_faces()) > 0) | Person.hidden.is_(True)
            )
        else:
            statement = statement.where(
                *visible_faces(), Face.person_id.in_(supported_people(self.store.minimum_faces()))
            )
        with self.store.session() as session:
            rows = list(session.execute(statement))
            if not rows:
                return []
            # Catalogs can contain EXIF-formatted dates, ISO dates, and older undated records.
            capture_day = func.coalesce(
                func.julianday(func.replace(func.substr(Photo.capture, 1, 10), ":", "-")),
                func.julianday(Photo.mtime_ns / 1_000_000_000, "unixepoch", "start of day"),
            )
            candidates = (
                select(
                    Face.person_id,
                    Face.thumbnail,
                    Face.id,
                    Face.ignored,
                    Face.score,
                    func.coalesce(Face.cover_pose, int(CoverPose.UNKNOWN)).label("cover_pose"),
                    ((Face.y2 - Face.y1) * Photo.height > (Face.x2 - Face.x1) * Photo.width).label(
                        "portrait_crop"
                    ),
                    ((Face.x2 - Face.x1) * (Face.y2 - Face.y1) * Photo.width * Photo.height).label(
                        "face_area_pixels"
                    ),
                    capture_day.label("capture_day"),
                    func.max(capture_day)
                    .over(partition_by=(Face.person_id, Face.ignored))
                    .label("latest_capture_day"),
                )
                .join(Photo, Photo.id == Face.photo_id)
                .where(
                    Face.person_id.in_([row[0] for row in rows]),
                    Face.thumbnail != "",
                    *visible_faces(),
                )
            )
            if not include_ignored:
                candidates = candidates.where(Face.ignored.is_(False))
            covers = candidates.subquery().c
            recent = covers.capture_day >= covers.latest_capture_day - FACE_COVER_WINDOW_DAYS
            examples = select(
                covers.person_id,
                covers.thumbnail,
                func.row_number()
                .over(
                    partition_by=covers.person_id,
                    order_by=(
                        covers.ignored,
                        recent.desc(),
                        covers.cover_pose.desc(),
                        covers.portrait_crop.desc(),
                        covers.score.desc(),
                        covers.face_area_pixels.desc(),
                        covers.capture_day.desc(),
                        covers.id,
                    ),
                )
                .label("rank"),
            ).subquery()
            crops = {
                pid: crop
                for pid, crop in session.execute(
                    select(examples.c.person_id, examples.c.thumbnail).where(examples.c.rank == 1)
                )
            }
            return [
                PersonCard(pid, name or f"Person {pid}", count, hidden, crops.get(pid))
                for pid, name, count, hidden in rows
            ]

    def faces(
        self,
        person_id: int | None = None,
        photo_id: int | None = None,
        offset: int = 0,
        limit: int | None = 100,
        include_ignored: bool = False,
        *,
        newest_first: bool = False,
    ) -> list[FaceCard]:
        """Read current detections in ID or capture order, with optional pagination and hidden-group review."""
        supported = Face.person_id.in_(supported_people(self.store.minimum_faces()))
        statement = (
            select(Face, Person.name, supported)
            .outerjoin(Person, Face.person_id == Person.id)
            .join(Photo, Photo.id == Face.photo_id)
            .where(*visible_faces())
        )
        if person_id is not None:
            statement = statement.where(Face.person_id == person_id)
        if photo_id is not None:
            statement = statement.where(Face.photo_id == photo_id)
        if not include_ignored:
            statement = statement.where(Face.ignored.is_(False), supported)
        if newest_first:
            statement = statement.order_by(Photo.capture.desc(), Photo.id)
        statement = statement.order_by(Face.id).offset(offset).limit(limit)
        with self.store.session() as session:
            return [
                FaceCard(
                    face.id,
                    face.photo_id,
                    face.person_id,
                    name or (f"Person {face.person_id}" if face.person_id else "Unassigned"),
                    face.thumbnail,
                    (face.x1, face.y1, face.x2, face.y2),
                    face.locked,
                    face.ignored,
                    not bool(is_supported),
                )
                for face, name, is_supported in session.execute(statement)
            ]

    def rename(self, person_id: int, name: str) -> list[PersonNameMatch]:
        """Name a group and lock its faces, or return conflicts for confirmation without editing.

        Compare saved names case-insensitively across all unmerged groups, including hidden ones.
        """
        name = name.strip()
        if not name or len(name) > 200:
            raise ValueError("Enter a name of 1–200 characters")
        with self.store.session.begin() as session:
            person = session.get(Person, person_id)
            if person is None or person.merged_into is not None:
                raise ValueError("Person no longer exists")
            key = name.casefold()
            candidates = session.execute(
                select(Person.id, Person.name, Person.hidden)
                .where(Person.id != person_id, Person.merged_into.is_(None), Person.name != "")
                .order_by(Person.id)
            )
            matches = [
                PersonNameMatch(pid, saved_name, hidden)
                for pid, saved_name, hidden in candidates
                if saved_name.strip().casefold() == key
            ]
            if matches:
                return matches
            person.name = name
            # Naming a group confirms its existing membership, not later suggestions.
            session.execute(update(Face).where(Face.person_id == person_id).values(locked=True))
            return []

    def set_person_hidden(self, person_id: int, hidden: bool) -> None:
        """Set reversible person-level visibility without changing face corrections."""
        with self.store.session.begin() as session:
            person = session.get(Person, person_id)
            if person is None or person.merged_into is not None:
                raise ValueError("Person no longer exists")
            person.hidden = hidden

    def assign(
        self, face_ids: list[int], person_id: int | None = None, reject_current: bool = False
    ) -> int:
        """Lock selected faces to an identity and retain negative matches when rejecting a prior assignment."""
        if not face_ids:
            raise ValueError("Select at least one face")
        with self.store.session.begin() as session:
            person = session.get(Person, person_id) if person_id is not None else Person(name="")
            if person is None or person.merged_into is not None:
                raise ValueError("Target person no longer exists")
            session.add(person)
            session.flush()
            for face_id in set(face_ids):
                face = session.get(Face, face_id)
                if face is None:
                    raise ValueError("Face no longer exists")
                if reject_current and face.person_id is not None and face.person_id != person.id:
                    session.merge(FaceRejection(face_id=face.id, person_id=face.person_id))
                session.execute(
                    delete(FaceRejection).where(
                        FaceRejection.face_id == face.id, FaceRejection.person_id == person.id
                    )
                )
                face.person_id, face.locked, face.ignored = person.id, True, False
            return person.id

    def confirm(self, face_ids: list[int]) -> None:
        """Lock selected suggested face assignments as authoritative user corrections."""
        with self.store.session.begin() as session:
            session.execute(update(Face).where(Face.id.in_(face_ids)).values(locked=True))

    def ignore(self, face_ids: list[int], ignored: bool = True) -> None:
        """Apply or restore explicit manual ignores without deriving permanent small-group ignores."""
        with self.store.session.begin() as session:
            session.execute(
                update(Face).where(Face.id.in_(face_ids)).values(ignored=ignored, locked=True)
            )

    def merge(self, source_id: int, target_id: int) -> None:
        """Merge compatible identities while retaining locks and resolving prior negative matches."""
        if source_id == target_id:
            raise ValueError("Choose a different target person")
        with self.store.session.begin() as session:
            source, target = session.get(Person, source_id), session.get(Person, target_id)
            if source is None or target is None or source.merged_into or target.merged_into:
                raise ValueError("Source or target person no longer exists")
            self._merge_people(session, source, target)

    @staticmethod
    def _merge_people(session: Session, source: Person, target: Person) -> None:
        """Transfer assignments and corrections within the caller's write transaction."""
        # Transfer negative constraints, preserving uniqueness when both targets were rejected.
        session.connection().exec_driver_sql(
            "INSERT OR IGNORE INTO face_rejections (face_id,person_id) "
            "SELECT face_id,? FROM face_rejections WHERE person_id=?",
            (target.id, source.id),
        )
        session.execute(delete(FaceRejection).where(FaceRejection.person_id == source.id))
        session.execute(
            update(Face)
            .where(Face.person_id.in_([source.id, target.id]))
            .values(person_id=target.id, locked=True)
        )
        session.execute(
            delete(FaceRejection).where(
                FaceRejection.person_id == target.id,
                FaceRejection.face_id.in_(select(Face.id).where(Face.person_id == target.id)),
            )
        )
        if not target.name and source.name:
            target.name = source.name
        source.merged_into = target.id

    @staticmethod
    def _merge_conflicts(session: Session, person_id: int) -> set[int]:
        """Find groups sharing a current photo or a recorded negative match."""
        current = (
            select(Face.id, Face.photo_id, Face.person_id)
            .join(Photo, Photo.id == Face.photo_id)
            .where(*visible_faces(), Face.ignored.is_(False), Face.person_id.is_not(None))
            .cte("current_faces")
        )
        own = current.alias()
        photo_conflicts = (
            select(current.c.person_id)
            .join(own, own.c.photo_id == current.c.photo_id)
            .where(own.c.person_id == person_id)
        )
        outgoing = (
            select(FaceRejection.person_id)
            .join(current, current.c.id == FaceRejection.face_id)
            .where(current.c.person_id == person_id)
        )
        incoming = (
            select(current.c.person_id)
            .join(FaceRejection, current.c.id == FaceRejection.face_id)
            .where(FaceRejection.person_id == person_id)
        )
        return set(session.scalars(photo_conflicts.union(outgoing, incoming)))

    def suggest_merge(
        self,
        person_id: int,
        threshold: float,
        cancel: threading.Event,
        *,
        excluded_person_ids: frozenset[int] = frozenset(),
    ) -> MergeSuggestion | None:
        """Find the strongest eligible duplicate backed by two independent photo pairs.

        Exclusions let a review session pass over unavailable previews without saving a rejection.
        """
        suggestions = self.suggest_merges(
            person_id, threshold, cancel, limit=1, excluded_person_ids=excluded_person_ids
        )
        return suggestions[0] if suggestions else None

    def suggest_merges(
        self,
        person_id: int,
        threshold: float,
        cancel: threading.Event,
        *,
        limit: int = 12,
        excluded_person_ids: frozenset[int] = frozenset(),
    ) -> list[MergeSuggestion]:
        """Find a bounded batch of distinct candidates ranked by independent photo evidence."""
        if limit < 1:
            return []
        with self.store.session() as session:
            person = session.get(Person, person_id)
            if person is None or person.hidden or person.merged_into is not None:
                return []
            own_faces = (
                face for face, _ in self._merge_review_rows(session, Face.person_id == person_id)
            )
            own_samples = {
                model_id: self._merge_samples(faces)
                for model_id, faces in groupby(own_faces, key=lambda face: face.model_id)
            }
            own_samples = {
                model_id: samples for model_id, samples in own_samples.items() if len(samples) >= 2
            }
            if not own_samples or cancel.is_set():
                return []
            blocked = self._merge_conflicts(session, person_id) | excluded_person_ids
            candidates = self._merge_review_rows(
                session, Face.person_id != person_id, Face.model_id.in_(own_samples)
            )
            minimum_score = max(0.60, threshold - 0.04)
            ranked: dict[int, tuple[float, MergeSuggestion]] = {}
            for (candidate_id, model_id, name), rows in groupby(
                candidates,
                key=lambda row: (row[0].person_id, row[0].model_id, row[1]),
            ):
                if cancel.is_set():
                    return []
                if (
                    candidate_id is None
                    or candidate_id in blocked
                    or (name and person.name and name.casefold() != person.name.casefold())
                ):
                    continue
                samples = self._merge_samples(row[0] for row in rows)
                cutoff = ranked[candidate_id][0] if candidate_id in ranked else minimum_score
                evidence = self._merge_evidence(own_samples[model_id], samples, cutoff)
                if evidence is None:
                    continue
                score, own_face, other_face, own_second, other_second = evidence
                own_example = MergeExample(own_face.id, person.id, person.name, own_face.thumbnail)
                other_example = MergeExample(
                    other_face.id, candidate_id, name, other_face.thumbnail
                )
                suggestion = (
                    MergeSuggestion(own_example, other_example, (own_second.id, other_second.id))
                    if name and not person.name
                    else MergeSuggestion(
                        other_example, own_example, (other_second.id, own_second.id)
                    )
                )
                ranked[candidate_id] = (score, suggestion)
                if len(ranked) > limit:
                    worst = min(ranked, key=lambda candidate: (ranked[candidate][0], -candidate))
                    del ranked[worst]
                if len(ranked) == limit:
                    minimum_score = min(score for score, _ in ranked.values())
            if cancel.is_set() or not ranked:
                return []
            suggestions = [pair for _, pair in sorted(ranked.values(), key=lambda item: -item[0])]
            face_ids = {
                example.face_id for pair in suggestions for example in (pair.source, pair.target)
            }
            dates = {
                face_id: capture
                for face_id, capture in session.execute(
                    select(Face.id, Photo.capture).join(Photo).where(Face.id.in_(face_ids))
                )
            }
            return [
                MergeSuggestion(
                    replace(pair.source, capture=dates.get(pair.source.face_id, "")),
                    replace(pair.target, capture=dates.get(pair.target.face_id, "")),
                    pair.support,
                )
                for pair in suggestions
            ]

    @staticmethod
    def _merge_review_rows(
        session: Session, *filters: ColumnElement[bool]
    ) -> Iterator[tuple[Face, str]]:
        """Stream at most twelve date-spread photos per eligible group and model."""
        partition = (Face.person_id, Face.model_id)
        ranked = (
            select(
                Face.id,
                func.row_number()
                .over(partition_by=partition, order_by=(Photo.capture, Photo.id, Face.id))
                .label("rank"),
                func.count().over(partition_by=partition).label("population"),
            )
            .join(Photo, Photo.id == Face.photo_id)
            .join(Person, Person.id == Face.person_id)
            .where(
                *visible_faces(),
                Face.ignored.is_(False),
                Person.hidden.is_(False),
                Person.merged_into.is_(None),
                *filters,
            )
            .subquery()
        )
        # Keep two examples at each end so a recent or early appearance can supply both matches.
        rows = session.execute(
            select(Face, Person.name)
            .join(Person, Person.id == Face.person_id)
            .join(ranked, ranked.c.id == Face.id)
            .where(
                (ranked.c.rank <= 2)
                | (ranked.c.rank >= ranked.c.population - 1)
                | ((ranked.c.rank - 1) % func.max(1, (ranked.c.population + 6) // 8) == 0)
            )
            .order_by(Face.person_id, Face.model_id, ranked.c.rank)
            .execution_options(yield_per=64)
        )
        return ((face, name) for face, name in rows)

    @staticmethod
    def _merge_evidence(
        own_samples: list[tuple[Face, tuple[float, ...]]],
        other_samples: list[tuple[Face, tuple[float, ...]]],
        minimum_score: float,
    ) -> tuple[float, Face, Face, Face, Face] | None:
        """Rank independent pairs by their weaker score and return both supporting pairs."""
        matches = [
            (score, left, right)
            for left, left_vector in own_samples
            for right, right_vector in other_samples
            if (score := cosine(left_vector, right_vector)) > minimum_score
        ]
        matches.sort(key=lambda match: match[0], reverse=True)
        for index, (weaker_score, left, right) in enumerate(matches):
            for _, stronger_left, stronger_right in matches[:index]:
                if (
                    left.photo_id != stronger_left.photo_id
                    and right.photo_id != stronger_right.photo_id
                ):
                    return weaker_score, stronger_left, stronger_right, left, right
        return None

    def refine_merge_suggestions(
        self,
        suggestions: list[MergeSuggestion],
        provider: FaceProvider,
        threshold: float,
        cancel: threading.Event,
    ) -> list[MergeSuggestion]:
        """Recheck both independent pairs in one alternate model without updating the catalog."""
        face_ids = {
            face_id
            for pair in suggestions
            if pair.support is not None
            for face_id in (pair.source.face_id, pair.target.face_id, *pair.support)
        }
        if not face_ids or cancel.is_set():
            return []
        with self.store.session() as session:
            rows = session.execute(
                select(Face, Photo)
                .join(Photo)
                .where(*visible_faces(), Face.id.in_(face_ids), Face.ignored.is_(False))
            )
            examples = {face.id: (face, photo) for face, photo in rows}
            photo_ids = {photo.id for _, photo in examples.values()}
            visible = session.scalars(
                select(Face).join(Photo).where(*visible_faces(), Face.photo_id.in_(photo_ids))
            )
            boxes: dict[tuple[int, str], list[FaceBox]] = {}
            for face in visible:
                boxes.setdefault((face.photo_id, face.model_id), []).append(
                    (face.x1, face.y1, face.x2, face.y2)
                )

        detections: dict[int, list[Detection]] = {}
        vectors: dict[int, tuple[float, ...]] = {}
        for face, photo in examples.values():
            if cancel.is_set():
                return []
            if photo.id not in detections:
                try:
                    with face_image(photo) as image:
                        detections[photo.id] = provider.detect(image)
                except OSError:
                    detections[photo.id] = []
            box = (face.x1, face.y1, face.x2, face.y2)
            matches = [
                detection
                for detection in detections[photo.id]
                if face_box_overlap(box, detection.box) >= 0.5
            ]
            if (
                len(matches) == 1
                and sum(
                    face_box_overlap(stored, matches[0].box) >= 0.5
                    for stored in boxes.get((photo.id, face.model_id), ())
                )
                == 1
            ):
                try:
                    vectors[face.id] = normalize(matches[0].embedding)
                except ValueError:
                    continue

        ranked: list[tuple[float, MergeSuggestion]] = []
        for pair in suggestions:
            if cancel.is_set():
                return []
            if pair.support is None:
                continue
            left, right = pair.support
            sources, targets = (pair.source.face_id, left), (pair.target.face_id, right)
            if any(face_id not in vectors for face_id in (*sources, *targets)):
                continue
            evidence = self._merge_evidence(
                [(examples[face_id][0], vectors[face_id]) for face_id in sources],
                [(examples[face_id][0], vectors[face_id]) for face_id in targets],
                threshold,
            )
            if evidence is not None:
                ranked.append((evidence[0], pair))
        return [pair for _, pair in sorted(ranked, key=lambda item: -item[0])]

    @staticmethod
    def _merge_samples(faces: Iterable[Face]) -> list[tuple[Face, tuple[float, ...]]]:
        """Read valid embeddings from the bounded photo sample for merge evidence."""
        samples: list[tuple[Face, tuple[float, ...]]] = []
        photos: set[int] = set()
        for face in faces:
            if face.photo_id in photos:
                continue
            try:
                vector = read_embedding(face.embedding_path)
            except (OSError, TypeError, ValueError):
                log.warning("Could not read face %s for merge review", face.id)
                continue
            samples.append((face, vector))
            photos.add(face.photo_id)
        return samples

    def decide_merge(self, suggestion: MergeSuggestion, *, merge: bool) -> None:
        """Apply a reviewed merge or save reciprocal negative matches and the reviewed anchors."""
        with self.store.session.begin() as session:
            session.connection().exec_driver_sql("BEGIN IMMEDIATE")
            groups, faces = self._reviewed_pair(session, suggestion)
            source, target = groups
            if target.id in self._merge_conflicts(session, source.id):
                raise ValueError("These groups changed. Review a new suggestion.")
            if merge:
                self._merge_people(session, source, target)
            else:
                self._keep_separate(session, source, target, faces)

    def decide_merge_batch(
        self, person_id: int, decisions: list[tuple[MergeSuggestion, bool]]
    ) -> int:
        """Apply an entire reviewed batch atomically and return the surviving group ID."""
        if not decisions:
            return person_id
        destination_id = batch_merge_destination(
            person_id, (suggestion for suggestion, merge in decisions if merge)
        )
        with self.store.session.begin() as session:
            session.connection().exec_driver_sql("BEGIN IMMEDIATE")
            blocked = self._merge_conflicts(session, person_id)
            reviewed: dict[int, tuple[bool, list[Face]]] = {}
            groups: dict[int, Person] = {}
            for suggestion, merge in decisions:
                other_id = suggestion.other(person_id).person_id
                if other_id in blocked or other_id in reviewed:
                    raise ValueError("These groups changed. Review a new batch.")
                pair, faces = self._reviewed_pair(session, suggestion)
                groups.update((group.id, group) for group in pair)
                reviewed[other_id] = (merge, faces)
            destination = groups[destination_id]
            sources = {candidate_id for candidate_id, (merge, _) in reviewed.items() if merge}
            sources.add(person_id)
            sources.discard(destination_id)
            for source_id in sorted(sources):
                if source_id in self._merge_conflicts(session, destination_id):
                    raise ValueError(
                        "Selected groups share a photo or have a prior Keep separate decision."
                    )
                self._merge_people(session, groups[source_id], destination)
                session.flush()
            for other_id, (merge, faces) in reviewed.items():
                if not merge:
                    self._keep_separate(session, destination, groups[other_id], faces)
        return destination_id

    @staticmethod
    def _reviewed_pair(
        session: Session, suggestion: MergeSuggestion
    ) -> tuple[list[Person], list[Face]]:
        """Revalidate that both snapshots still refer to compatible and visible face assignments."""
        groups = []
        faces = []
        for example in (suggestion.source, suggestion.target):
            person = session.get(Person, example.person_id)
            face = session.scalar(
                select(Face)
                .join(Photo, Photo.id == Face.photo_id)
                .where(*visible_faces(), Face.id == example.face_id, Face.ignored.is_(False))
            )
            if (
                person is None
                or person.hidden
                or person.merged_into is not None
                or person.name != example.name
                or face is None
                or face.person_id != person.id
            ):
                raise ValueError("These groups changed. Review a new suggestion.")
            groups.append(person)
            faces.append(face)
        if groups[0].id == groups[1].id or faces[0].model_id != faces[1].model_id:
            raise ValueError("These groups changed. Review a new suggestion.")
        if suggestion.support is not None:
            supporting = {
                face.id: face
                for face in session.scalars(
                    select(Face)
                    .join(Photo)
                    .where(
                        *visible_faces(), Face.id.in_(suggestion.support), Face.ignored.is_(False)
                    )
                )
            }
            for face, support_id in zip(faces, suggestion.support, strict=True):
                support = supporting.get(support_id)
                if (
                    support is None
                    or support.person_id != face.person_id
                    or support.model_id != face.model_id
                    or support.photo_id == face.photo_id
                ):
                    raise ValueError("These groups changed. Review a new suggestion.")
        return groups, faces

    @staticmethod
    def _keep_separate(session: Session, left: Person, right: Person, faces: list[Face]) -> None:
        """Lock the reviewed crops and retain reciprocal negatives in their model space."""
        for face in faces:
            face.locked = True
        for own, other in ((left, right), (right, left)):
            members = (
                select(Face.id, literal(other.id))
                .join(Photo, Photo.id == Face.photo_id)
                .where(
                    *visible_faces(),
                    Face.person_id == own.id,
                    Face.ignored.is_(False),
                    Face.model_id == faces[0].model_id,
                )
            )
            session.execute(
                insert(FaceRejection)
                .from_select(["face_id", "person_id"], members)
                .on_conflict_do_nothing()
            )

    def index(
        self,
        provider: FaceProvider,
        cancel: threading.Event,
        progress: Callable[[str], None] = lambda _: None,
        *,
        photo_progress: Callable[[str, int, int], None] | None = None,
    ) -> tuple[int, int]:
        """Infer current photos with an injected local provider and checksum-specific caching.

        Return ``(indexed, errors)``. Keep embeddings and crops in private external storage and
        preserve compatible manual corrections; originals are read-only and weights never download.
        The optional progress callback reports the phase, checked photos, and initial total.
        """
        self.assets.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.assets.chmod(0o700)
        done = errors = 0
        total, photos = self.store.photos_for_ai()
        pose_provider = provider if isinstance(provider, CoverPoseProvider) else None
        checked = 0
        last_report = monotonic()
        if photo_progress is not None:
            photo_progress("Checking photos", 0, total)
        for photo in photos:
            if cancel.is_set():
                return done, errors
            try:
                with self.store.session() as session:
                    run = session.get(FaceRun, (photo.id, provider.model_id))
                    cached = bool(run and run.source_checksum == photo.checksum)
                    if cached:
                        faces = list(
                            session.scalars(
                                select(Face).where(
                                    Face.photo_id == photo.id,
                                    (
                                        (Face.model_id == provider.model_id)
                                        & (Face.source_checksum == photo.checksum)
                                    )
                                    | Face.active.is_(True),
                                )
                            )
                        )
                        records = [
                            face
                            for face in faces
                            if face.model_id == provider.model_id
                            and face.source_checksum == photo.checksum
                        ]
                        needs_activation = any(not face.active for face in records) or any(
                            face.active
                            and (
                                face.model_id != provider.model_id
                                or face.source_checksum != photo.checksum
                            )
                            for face in faces
                        )
                        cached = all(
                            Path(f.embedding_path).is_file() and Path(f.thumbnail).is_file()
                            for f in records
                        )
                if cached:
                    try:
                        cached = all(
                            len(read_embedding(face.embedding_path)) == face.dimensions
                            for face in records
                        )
                    except (OSError, ValueError, TypeError):
                        cached = False
                if cached:
                    if pose_provider is not None and any(
                        face.cover_pose is None for face in records
                    ):
                        self._refresh_cover_poses(photo, records, pose_provider, cancel)
                    if cancel.is_set():
                        return done, errors
                    if needs_activation:
                        self._activate(photo, provider.model_id)
                    continue
                self._detect(photo, provider, cancel)
                if cancel.is_set():
                    return done, errors
                done += 1
                progress(f"Faces: indexed {done} photos · {errors} errors · {photo.filename}")
            except Exception:
                errors += 1
                log.exception("Face indexing failed for %s", photo.path)
                progress(f"Face indexing error: {photo.filename} (see application log)")
            finally:
                if not cancel.is_set():
                    checked += 1
                    if photo_progress is not None and (
                        checked <= 20
                        or checked % 16 == 0
                        or checked == total
                        or monotonic() - last_report >= 1
                    ):
                        photo_progress("Checking photos", checked, total)
                        last_report = monotonic()
        return done, errors

    def _refresh_cover_poses(
        self,
        photo: Photo,
        records: list[Face],
        provider: CoverPoseProvider,
        cancel: threading.Event,
    ) -> None:
        """Backfill pose for cached detections while keeping their assets and assignments intact."""
        with face_image(photo) as image:
            locations = sorted(provider.detect_cover_poses(image), key=lambda location: location[0])
        if cancel.is_set():
            return
        with self.store.session.begin() as session:
            current = session.get(Photo, photo.id)
            if (
                current is None
                or current.checksum != photo.checksum
                or current.missing
                or current.trashed
            ):
                return
            for face in records:
                if face.cover_pose is not None:
                    continue
                pose = CoverPose.UNKNOWN
                # Only reuse detector metadata when the ordinal and clamped box still agree.
                if len(records) == len(locations) and 0 <= face.ordinal < len(locations):
                    box, estimated_pose = locations[face.ordinal]
                    existing_box = (face.x1, face.y1, face.x2, face.y2)
                    if all(
                        math.isfinite(coordinate)
                        and math.isclose(max(0.0, min(1.0, coordinate)), stored, abs_tol=0.001)
                        for coordinate, stored in zip(box, existing_box, strict=True)
                    ):
                        pose = estimated_pose
                session.execute(
                    update(Face)
                    .where(
                        Face.id == face.id,
                        Face.photo_id == photo.id,
                        Face.model_id == provider.model_id,
                        Face.source_checksum == photo.checksum,
                        Face.cover_pose.is_(None),
                    )
                    .values(cover_pose=int(pose))
                )

    def _activate(self, photo: Photo, model_id: str) -> None:
        """Reactivate cached detections only for the unchanged, available source snapshot."""
        with self.store.session.begin() as session:
            current = session.get(Photo, photo.id)
            if (
                current is None
                or current.checksum != photo.checksum
                or current.missing
                or current.trashed
            ):
                return
            session.execute(update(Face).where(Face.photo_id == photo.id).values(active=False))
            session.execute(
                update(Face)
                .where(
                    Face.photo_id == photo.id,
                    Face.model_id == model_id,
                    Face.source_checksum == photo.checksum,
                )
                .values(active=True)
            )

    def _detect(self, photo: Photo, provider: FaceProvider, cancel: threading.Event) -> None:
        """Create face assets and remove only private unreferenced staging files on failure."""
        created: list[Path] = []
        obsolete: list[Path] = []
        committed = False
        try:
            committed = self._detect_impl(photo, provider, cancel, created, obsolete)
        finally:
            for path in obsolete if committed else created:
                # Delete only pidx-generated assets within this service's private directory.
                if (
                    path.parent == self.assets
                    and len(path.stem) == 32
                    and all(c in "0123456789abcdef" for c in path.stem)
                ):
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        log.warning("Could not remove unreferenced face asset %s", path)

    def _detect_impl(
        self,
        photo: Photo,
        provider: FaceProvider,
        cancel: threading.Event,
        created: list[Path],
        obsolete: list[Path],
    ) -> bool:
        """Infer one unchanged photo and commit detections while preserving matching corrections."""
        with face_image(photo) as image:
            detections = sorted(provider.detect(image), key=lambda item: item.box)
            prepared = []
            for ordinal, detection in enumerate(detections):
                if cancel.is_set():
                    return False
                vector = normalize(detection.embedding)
                if len(detection.box) != 4 or not all(math.isfinite(v) for v in detection.box):
                    raise ValueError("Invalid face bounding box")
                x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in detection.box]
                if (
                    x2 <= x1
                    or y2 <= y1
                    or not math.isfinite(detection.score)
                    or not 0 <= detection.score <= 1
                ):
                    raise ValueError("Invalid face detection")
                token = uuid.uuid4().hex
                embedding = self.assets / f"{token}.json"
                crop_path = self.assets / f"{token}.jpg"
                created.extend([embedding, crop_path])
                embedding.write_text(json.dumps(vector))
                embedding.chmod(0o600)
                crop = image.crop(
                    (
                        int(x1 * image.width),
                        int(y1 * image.height),
                        max(int(x1 * image.width) + 1, int(x2 * image.width)),
                        max(int(y1 * image.height) + 1, int(y2 * image.height)),
                    )
                )
                crop.thumbnail((160, 160))
                crop.save(crop_path, format="JPEG", quality=90)
                crop_path.chmod(0o600)
                prepared.append(
                    dict(
                        photo_id=photo.id,
                        model_id=provider.model_id,
                        source_checksum=photo.checksum,
                        ordinal=ordinal,
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        score=detection.score,
                        cover_pose=int(detection.cover_pose),
                        embedding_path=str(embedding),
                        dimensions=len(vector),
                        thumbnail=str(crop_path),
                    )
                )
        if cancel.is_set():
            return False
        with self.store.session.begin() as session:
            current = session.get(Photo, photo.id)
            if (
                current is None
                or current.checksum != photo.checksum
                or current.missing
                or current.trashed
            ):
                raise OSError("Catalog changed during face inference")
            session.execute(update(Face).where(Face.photo_id == photo.id).values(active=False))
            for values in prepared:
                face = session.scalar(
                    select(Face).where(
                        Face.photo_id == photo.id,
                        Face.model_id == provider.model_id,
                        Face.source_checksum == photo.checksum,
                        Face.ordinal == values["ordinal"],
                    )
                )
                if face is None:
                    session.add(Face(**values))
                else:
                    obsolete.extend([Path(face.embedding_path), Path(face.thumbnail)])
                    # Asset regeneration preserves assignments, ignores and locked corrections.
                    for key, value in values.items():
                        setattr(face, key, value)
                    face.active = True
            session.merge(
                FaceRun(
                    photo_id=photo.id, model_id=provider.model_id, source_checksum=photo.checksum
                )
            )
        return True

    def cluster(
        self,
        threshold: float,
        cancel: threading.Event,
        progress: Callable[[str], None] = lambda _: None,
        regroup: bool = False,
    ) -> int:
        """Group compatible face embeddings while preserving authoritative user corrections."""
        if not 0.1 <= threshold <= 0.99:
            raise ValueError("Invalid similarity threshold")
        if cancel.is_set():
            return 0
        if regroup:
            with self.store.session.begin() as session:
                session.execute(
                    update(Face)
                    .where(
                        Face.locked.is_(False),
                        Face.ignored.is_(False),
                        Face.active.is_(True),
                        (Face.person_id.is_(None))
                        | Face.person_id.in_(select(Person.id).where(Person.hidden.is_(False))),
                    )
                    .values(person_id=None)
                )
        # Keep one SQLite connection so data_version distinguishes other catalog
        # writers from assignments made by this pass.
        with self.store.engine.connect() as connection:
            return self._cluster(connection, threshold, cancel, progress)

    def _cluster(
        self,
        connection: Connection,
        threshold: float,
        cancel: threading.Event,
        progress: Callable[[str], None],
    ) -> int:
        """Update the representative snapshot across short, individually committed assignments."""
        scorers: dict[str, FaceScorer] = {}
        version = None
        count = last_id = 0
        minimum_anchor = min(0.98, threshold + 0.05)
        next_face = (
            select(Face, Photo.capture, Photo.metadata_json, Photo.latitude, Photo.longitude)
            .join(Photo, Face.photo_id == Photo.id)
            .where(
                *visible_faces(),
                Face.id > bindparam("last_face_id"),
                Face.person_id.is_(None),
                Face.ignored.is_(False),
                Face.locked.is_(False),
            )
            .order_by(Face.id)
            .limit(1)
        )
        rejected = select(FaceRejection.person_id).where(
            FaceRejection.face_id == bindparam("face_id")
        )
        same_photo = select(Face.person_id).where(
            Face.photo_id == bindparam("photo_id"),
            Face.source_checksum == bindparam("source_checksum"),
            Face.active.is_(True),
            Face.ignored.is_(False),
            Face.person_id.is_not(None),
        )
        exclusions = rejected.union(same_photo)
        while not cancel.is_set():
            with self.store.session(bind=connection) as session:
                current_version = (
                    session.connection().exec_driver_sql("PRAGMA data_version").scalar()
                )
                if version != current_version:
                    scorers.clear()
                    version = current_version
                row = session.execute(next_face, {"last_face_id": last_id}).one_or_none()
                if row is None:
                    break
                face, capture, metadata, latitude, longitude = row
                scorer = scorers.get(face.model_id)
                representatives = (
                    list(self._representatives(session, face.model_id)) if scorer is None else []
                )
                excluded = {
                    person_id
                    for person_id in session.scalars(
                        exclusions,
                        {
                            "face_id": face.id,
                            "photo_id": face.photo_id,
                            "source_checksum": face.source_checksum,
                        },
                    )
                    if person_id is not None
                }

            if scorer is None:
                scorer = FaceScorer()
                for representative, locked in representatives:
                    if cancel.is_set():
                        return count
                    scorer.add(
                        representative,
                        read_embedding(representative.path),
                        -1.0 if locked else minimum_anchor,
                    )
                scorers[face.model_id] = scorer
            vector = read_embedding(face.embedding_path)
            context = CaptureContext.from_metadata(capture, metadata, latitude, longitude)
            best = scorer.closest(vector, context, excluded, threshold, cancel)
            best_id = best.person_id if best is not None else None
            if cancel.is_set():
                break
            with self.store.session(bind=connection) as session, session.begin():
                # Check for intervening writes and commit under the same short SQLite write lock.
                writer = session.connection()
                writer.exec_driver_sql("BEGIN IMMEDIATE")
                if cancel.is_set():
                    break
                if writer.exec_driver_sql("PRAGMA data_version").scalar() != version:
                    continue
                current = session.get(Face, face.id)
                last_id = face.id
                if (
                    current is None
                    or current.locked
                    or current.ignored
                    or current.person_id is not None
                ):
                    continue
                if best_id is None:
                    person = Person(name="")
                    session.add(person)
                    session.flush()
                    best_id = person.id
                current.person_id = best_id
            scorer.add(
                FaceRepresentative(face.id, best_id, face.photo_id, face.embedding_path, context),
                vector,
                minimum_anchor,
            )
            count += 1
            progress(f"Grouped {count} faces; suggestions need review")
        return count

    @staticmethod
    def _representatives(
        session: Session, model_id: str
    ) -> Iterable[tuple[FaceRepresentative, bool]]:
        """Read a bounded sample per person in this model, considering confirmed faces first."""
        partition = (Face.person_id, Face.locked)
        ranked = (
            select(
                Face.id,
                func.row_number().over(partition_by=partition, order_by=Face.id).label("rank"),
                func.count().over(partition_by=partition).label("population"),
            )
            .join(Photo, Photo.id == Face.photo_id)
            .where(
                *visible_faces(),
                Face.person_id.is_not(None),
                Face.ignored.is_(False),
                Face.model_id == model_id,
            )
            .subquery()
        )
        candidates = (
            select(
                Face.person_id,
                Face.id,
                Face.photo_id,
                Face.embedding_path,
                Face.locked,
                Photo.capture,
                Photo.metadata_json,
                Photo.latitude,
                Photo.longitude,
            )
            .join(Photo, Photo.id == Face.photo_id)
            .join(ranked, ranked.c.id == Face.id)
            # Spread the samples through each group's history, including both endpoints.
            .where(
                ((ranked.c.rank - 1) % func.max(1, (ranked.c.population + 10) // 12) == 0)
                | (ranked.c.rank == ranked.c.population)
            )
            .order_by(Face.person_id, Face.locked.desc(), ranked.c.rank)
        )
        for pid, face_id, photo_id, path, locked, capture, metadata, lat, lon in session.execute(
            candidates
        ):
            if pid is not None:
                yield (
                    FaceRepresentative(
                        face_id,
                        pid,
                        photo_id,
                        path,
                        CaptureContext.from_metadata(capture, metadata, lat, lon),
                    ),
                    locked,
                )
