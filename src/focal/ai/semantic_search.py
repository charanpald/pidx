"""Incremental semantic indexing, auto-tagging and SQL-filtered vector search."""

from __future__ import annotations

import hashlib
import heapq
import json
import logging
import threading
import uuid
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from pathlib import Path

from PIL import Image, ImageOps
from sqlalchemy import select, update

from focal.ai.clustering import cosine, normalize
from focal.ai.embeddings import EmbeddingProvider, SemanticConfig
from focal.ai.explore import (
    diversify,
    explore_queries,
    include_explore_vector,
    prompt_contrast,
)
from focal.ai.vector_index import SearchHit, VectorIndex, VectorRecord, check_cancel
from focal.core.search import SearchFilters
from focal.database.store import ImageEmbedding, Photo, Store
from focal.services.tags import TagService

log = logging.getLogger(__name__)
_DOCUMENT_PROMPTS = (
    "a scanned paper document with printed paragraphs",
    "a photo of a receipt, invoice, or filled-out form",
    "a photographed letter or page of handwritten notes",
    "a screenshot of a text document or spreadsheet",
)
_OTHER_IMAGE_PROMPTS = (
    "a camera photograph of people, objects, or scenery",
    "a poster, greeting card, advertisement, or graphic with decorative text",
    "a screenshot of a game or a social media feed",
)
_DOCUMENT_MARGIN = 0.03


class SemanticService:
    """Maintain local image vectors, protected tag decisions, and semantic retrieval."""

    def __init__(self, store: Store, assets: Path | None = None, use_faiss: bool = True) -> None:
        """Bind versioned local embeddings and optional vector acceleration to the catalog."""
        self.store = store
        self.assets = assets or Path(str(store.engine.url.database)).parent / "semantic"
        self.use_faiss = use_faiss
        self.inference_lock = threading.RLock()
        self.indices: dict[str, VectorIndex] = {}

    def records(self, model_id: str) -> Iterator[VectorRecord]:
        """Stream current checksum-valid embedding references for one model fingerprint."""
        with self.store.session() as session:
            statement = (
                select(ImageEmbedding)
                .join(Photo)
                .where(
                    ImageEmbedding.model_id == model_id,
                    Photo.missing.is_(False),
                    Photo.trashed.is_(False),
                    ImageEmbedding.source_checksum == Photo.checksum,
                )
                .order_by(ImageEmbedding.photo_id)
            )
            for row in session.scalars(statement).yield_per(256):
                yield VectorRecord(
                    row.photo_id, row.source_checksum, row.path, row.digest, row.dimensions
                )

    def vector_index(self, model_id: str) -> VectorIndex:
        """Reuse the persistent index for exactly one compatible model fingerprint."""
        if model_id not in self.indices:
            self.indices.clear()  # At most one full FAISS model space is resident.
            self.indices[model_id] = VectorIndex(self.assets / "indexes", model_id, self.use_faiss)
        return self.indices[model_id]

    def rebuild(self, model_id: str, cancel: threading.Event) -> None:
        """Rebuild the persistent vector snapshot from authoritative saved embeddings."""
        self.vector_index(model_id).ensure(lambda: self.records(model_id), cancel, rebuild=True)

    def index(
        self,
        provider: EmbeddingProvider,
        config: SemanticConfig,
        cancel: threading.Event,
        progress: Callable[[str], None] = lambda _: None,
        *,
        photo_progress: Callable[[str, int, int], None] | None = None,
    ) -> tuple[int, int]:
        """Index current photos with a paired local provider and versioned external embeddings.

        Return ``(processed, errors)`` and reuse compatible cached vectors. Protect manual tags
        and accepted/rejected decisions while refreshing unreviewed suggestions. Cancellation
        retains completed per-photo work and does not publish a partial vector generation.
        The optional progress callback reports the phase, checked photos, and initial total.
        """
        self.assets.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.assets.chmod(0o700)
        config.validate()
        vocabulary = list(config.vocabulary)
        text_vectors: list[tuple[float, ...]] | None = None
        text_contrast: tuple[float, ...] | None = None
        signature = config.tag_signature()
        done = errors = 0
        total, photos = self.store.photos_for_ai()
        checked = visited = 0
        if photo_progress is not None:
            photo_progress("Checking photos", 0, total)
        for photo in photos:
            if cancel.is_set():
                return done, errors
            new_path: Path | None = None
            new_digest = ""
            obsolete: Path | None = None
            committed = False
            try:
                with self.store.session() as session:
                    old = session.get(ImageEmbedding, (photo.id, provider.model_id))
                    cached = bool(old and old.source_checksum == photo.checksum)
                    if cached and old is not None:
                        try:
                            vector = _read_verified(old.path, old.digest, cancel)
                            cached = len(vector) == old.dimensions
                        except (OSError, ValueError, TypeError):
                            cached = False
                if (
                    cached
                    and old is not None
                    and old.tag_signature == signature
                    and old.is_document is not None
                ):
                    checked += 1
                    if checked % 50 == 0:
                        progress(f"Semantic: {checked} checked · {done} indexed · {errors} errors")
                    continue
                before = Path(photo.path).stat()
                if before.st_size != photo.size or before.st_mtime_ns != photo.mtime_ns:
                    raise OSError("Photo changed; rescan folders before semantic indexing")
                if not cached:
                    vector = self._encode_photo(provider, photo, cancel)
                    new_path = self.assets / (uuid.uuid4().hex + ".json")
                    data = json.dumps(vector).encode()
                    new_path.write_bytes(data)
                    new_path.chmod(0o600)
                    new_digest = hashlib.sha256(data).hexdigest()
                check_cancel(cancel)
                after = Path(photo.path).stat()
                if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
                    raise OSError("Photo changed during semantic inference")
                if text_contrast is None:
                    with self.inference_lock:
                        check_cancel(cancel)
                        prompts = [*_DOCUMENT_PROMPTS, *_OTHER_IMAGE_PROMPTS]
                        encoded = provider.encode_text(prompts)
                    if len(encoded) != len(prompts):
                        raise ValueError(
                            "Text encoder returned the wrong number of document embeddings"
                        )
                    normalized = [normalize(item) for item in encoded]
                    split = len(_DOCUMENT_PROMPTS)
                    text_contrast = prompt_contrast(normalized[:split], normalized[split:])
                if len(text_contrast) != len(vector):
                    raise ValueError("Image and document embedding dimensions differ")
                is_document = cosine(text_contrast, vector) > _DOCUMENT_MARGIN
                suggestions = []
                if config.auto_tags:
                    if text_vectors is None:
                        with self.inference_lock:
                            check_cancel(cancel)
                            encoded = provider.encode_text(
                                [f"a photo of {tag}" for tag in vocabulary]
                            )
                        if len(encoded) != len(vocabulary):
                            raise ValueError(
                                "Text provider returned the wrong number of tag embeddings"
                            )
                        text_vectors = [normalize(item) for item in encoded]
                    if any(len(item) != len(vector) for item in text_vectors):
                        raise ValueError("Image and text embedding dimensions differ")
                    suggestions = sorted(
                        (
                            (name, cosine(vector, item))
                            for name, item in zip(vocabulary, text_vectors, strict=True)
                        ),
                        key=lambda pair: (-pair[1], pair[0]),
                    )
                    suggestions = [
                        (name, score)
                        for name, score in suggestions[: config.max_tags]
                        if score >= config.tag_threshold
                    ]
                with self.store.session.begin() as session:
                    current = session.get(Photo, photo.id)
                    if (
                        current is None
                        or current.checksum != photo.checksum
                        or current.missing
                        or current.trashed
                    ):
                        raise OSError("Catalog changed during indexing")
                    row = session.get(ImageEmbedding, (photo.id, provider.model_id))
                    if new_path is not None:
                        if row is not None:
                            obsolete = Path(row.path)
                        session.merge(
                            ImageEmbedding(
                                photo_id=photo.id,
                                model_id=provider.model_id,
                                source_checksum=photo.checksum,
                                path=str(new_path),
                                digest=new_digest,
                                dimensions=len(vector),
                                tag_signature=signature,
                                is_document=is_document,
                            )
                        )
                    elif row is not None:
                        row.tag_signature = signature
                        row.is_document = is_document
                    # Only this model's unreviewed tags now represent the photo.
                    session.execute(
                        update(ImageEmbedding)
                        .where(
                            ImageEmbedding.photo_id == photo.id,
                            ImageEmbedding.model_id != provider.model_id,
                            ImageEmbedding.tag_signature != "",
                        )
                        .values(tag_signature="")
                    )
                    TagService.suggest(
                        session, photo.id, photo.checksum, provider.model_id, suggestions
                    )
                committed = True
                checked += 1
                done += 1
                progress(
                    f"Semantic: {checked} checked · {done} indexed · {errors} errors · {photo.filename}"
                )
            except Exception as error:
                from concurrent.futures import CancelledError

                if isinstance(error, CancelledError):
                    return done, errors
                errors += 1
                log.exception("Semantic indexing failed for %s", photo.path)
                progress(f"Semantic error: {photo.filename} (see application log)")
            finally:
                if not cancel.is_set():
                    visited += 1
                    if photo_progress is not None and (
                        visited <= 20 or visited % 16 == 0 or visited == total
                    ):
                        photo_progress("Checking photos", visited, total)
                remove = obsolete if committed else new_path
                if remove is not None and remove.parent == self.assets:
                    try:
                        remove.unlink(missing_ok=True)
                    except OSError:
                        log.warning("Could not remove obsolete semantic asset %s", remove)
        if not cancel.is_set():
            if photo_progress is not None:
                photo_progress("Building vector index", 0, 0)
            progress("Building persistent vector index…")
            self.vector_index(provider.model_id).ensure(
                lambda: self.records(provider.model_id), cancel
            )
        return done, errors

    def search(
        self,
        provider: EmbeddingProvider,
        query: str,
        filters: SearchFilters,
        cancel: threading.Event,
        limit: int = 200,
        *,
        live: bool = False,
    ) -> list[SearchHit]:
        """Rank filtered photos, streaming committed embeddings during active indexing."""
        filters.validate()
        query = query.strip()
        if not query:
            return [
                SearchHit(photo.id, 0.0) for photo in self.store.page(limit=limit, filters=filters)
            ]
        with self.inference_lock:
            check_cancel(cancel)
            vectors = provider.encode_text([query])
        if len(vectors) != 1:
            raise ValueError("Text encoder returned the wrong number of query embeddings")
        vector = normalize(vectors[0])
        if not live:
            index = self.vector_index(provider.model_id)
            index.ensure(lambda: self.records(provider.model_id), cancel)
        # SQL selects eligible IDs independently of semantic similarity. No approximate NLP parsing.
        statement = self.store.filter_statement(
            select(Photo.id).where(Photo.missing.is_(False), Photo.trashed.is_(False)), filters
        )
        with self.store.session() as session:
            allowed = set(session.scalars(statement))
        if live:
            candidates = self._saved_candidates(provider.model_id, vector, limit, cancel, allowed)
            return [hit for hit, _ in candidates]
        return index.search(vector, limit, cancel, allowed)

    def rerank(
        self,
        provider: EmbeddingProvider,
        query: str,
        filters: SearchFilters,
        shortlist: tuple[int, ...],
        cancel: threading.Event,
        progress: Callable[[str], None],
    ) -> list[SearchHit]:
        """Recheck a bounded shortlist with a paired model, leaving indexes and tags untouched."""
        if not shortlist:
            return []
        with self.inference_lock:
            check_cancel(cancel)
            encoded = provider.encode_text([query])
        if len(encoded) != 1:
            raise ValueError("Text encoder returned the wrong number of query embeddings")
        query_vector = normalize(encoded[0])
        photos = self.store.page(limit=len(shortlist), filters=filters, ranked_ids=shortlist)
        hits = []
        for checked, photo in enumerate(photos, 1):
            check_cancel(cancel)
            if photo.is_video:
                continue
            progress(f"Refining search results · {checked} of {len(photos)}")
            try:
                path = Path(photo.path)
                before = path.stat()
                if (before.st_size, before.st_mtime_ns) != (photo.size, photo.mtime_ns):
                    continue
                with self.store.session() as session:
                    saved = session.get(ImageEmbedding, (photo.id, provider.model_id))
                vector = None
                if saved is not None and saved.source_checksum == photo.checksum:
                    try:
                        vector = _read_verified(saved.path, saved.digest, cancel)
                    except (OSError, ValueError, TypeError):
                        pass
                if vector is None or len(vector) != len(query_vector):
                    vector = self._encode_photo(provider, photo, cancel)
                if len(vector) != len(query_vector):
                    raise ValueError("Text and image encoders have incompatible dimensions")
                after = path.stat()
                if (after.st_size, after.st_mtime_ns) == (photo.size, photo.mtime_ns):
                    hits.append(SearchHit(photo.id, cosine(query_vector, vector)))
            except OSError:
                continue
        check_cancel(cancel)
        current = {
            photo.id: photo.checksum
            for photo in self.store.page(
                limit=len(shortlist), filters=filters, ranked_ids=shortlist
            )
        }
        checksums = {photo.id: photo.checksum for photo in photos}
        return sorted(
            (hit for hit in hits if current.get(hit.photo_id) == checksums[hit.photo_id]),
            key=lambda hit: -hit.score,
        )

    def _encode_photo(
        self, provider: EmbeddingProvider, photo: Photo, cancel: threading.Event
    ) -> tuple[float, ...]:
        """Decode an oriented working image and encode it under the shared inference lock."""
        with Image.open(photo.path) as source:
            source.draft("RGB", (2400, 2400))
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((2400, 2400))
            with self.inference_lock:
                check_cancel(cancel)
                return normalize(provider.encode_image(image))

    def _saved_candidates(
        self,
        model_id: str,
        query: tuple[float, ...],
        limit: int,
        cancel: threading.Event,
        allowed: set[int] | None = None,
        *,
        keep_vectors: bool = False,
        include_vector: Callable[[Sequence[float]], bool] | None = None,
    ) -> list[tuple[SearchHit, tuple[float, ...]]]:
        """Rank committed vectors, optionally keeping only the winners for reranking."""
        if not 1 <= limit <= 1000:
            raise ValueError("Result limit must be 1–1000")
        if allowed is not None and not allowed:
            return []
        heap: list[tuple[float, int, tuple[float, ...]]] = []
        for record in self.records(model_id):
            check_cancel(cancel)
            if allowed is not None and record.photo_id not in allowed:
                continue
            try:
                vector = _read_verified(record.path, record.digest, cancel)
            except (OSError, ValueError, TypeError):
                # An asset may be getting replaced while this catalog snapshot is read.
                continue
            if len(vector) != record.dimensions:
                continue
            if len(vector) != len(query):
                raise ValueError("Text and image encoders have incompatible dimensions")
            if include_vector is not None and not include_vector(vector):
                continue
            entry = (cosine(query, vector), -record.photo_id, vector if keep_vectors else ())
            if len(heap) < limit:
                heapq.heappush(heap, entry)
            elif entry > heap[0]:
                heapq.heapreplace(heap, entry)
        return [
            (SearchHit(-photo_id, score), vector)
            for score, photo_id, vector in sorted(heap, reverse=True)
        ]

    def explore(
        self,
        provider: EmbeddingProvider,
        cancel: threading.Event,
        limit: int = 200,
        *,
        live: bool = False,
    ) -> list[SearchHit]:
        """Exclude likely text-heavy images before ranking and diversifying Explore photos."""
        if not 1 <= limit <= 200:
            raise ValueError("Explore result limit must be 1–200")
        check_cancel(cancel)
        if not live:
            index = self.vector_index(provider.model_id)
            index.ensure(lambda: self.records(provider.model_id), cancel)
            if index.manifest.get("count", 0) == 0:
                return []
        with self.inference_lock:
            check_cancel(cancel)
            query, text_contrast = explore_queries(provider)
        include_vector = partial(include_explore_vector, text_contrast)
        if live:
            saved = self._saved_candidates(
                provider.model_id,
                query,
                limit * 3,
                cancel,
                keep_vectors=True,
                include_vector=include_vector,
            )
            candidates = [hit for hit, _ in saved]
            vectors = {hit.photo_id: vector for hit, vector in saved}
        else:
            candidates = index.search(query, limit * 3, cancel, include_vector=include_vector)
            vectors = index.vectors_for({hit.photo_id for hit in candidates}, cancel)
        return diversify(candidates, vectors, limit, cancel)


def _read_verified(path: str, digest: str, cancel: threading.Event) -> tuple[float, ...]:
    """Verify and decode the same bytes from a private embedding asset."""
    check_cancel(cancel)
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Embedding file failed integrity verification")
    return normalize(json.loads(data))
