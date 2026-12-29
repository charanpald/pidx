"""Recoverable persistent FAISS index with a bounded-memory exact fallback."""

from __future__ import annotations

import fcntl
import hashlib
import heapq
import importlib.util
import json
import logging
import re
import shutil
import tempfile
import threading
import uuid
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from focal.ai.clustering import cosine, normalize, read_embedding
from focal.ai.model_catalog import file_digest

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class VectorRecord:
    """Reference an external embedding with source and model-generation integrity metadata."""

    photo_id: int
    checksum: str
    path: str
    digest: str
    dimensions: int

    def revision_bytes(self) -> bytes:
        """Serialize authoritative source identity for deterministic snapshot revision hashing."""
        return (
            json.dumps([self.photo_id, self.checksum, self.digest, self.dimensions]).encode()
            + b"\n"
        )


@dataclass(frozen=True)
class SearchHit:
    """Pair a catalog photo ID with an estimated cosine relevance score."""

    photo_id: int
    score: float


def check_cancel(cancel: threading.Event) -> None:
    """Raise cancellation before continuing semantic or snapshot work."""
    if cancel.is_set():
        raise CancelledError("Semantic operation cancelled")


class VectorIndex:
    """Publish verified persistent vector generations with an exact streaming fallback."""

    def __init__(self, root: Path, model_id: str, use_faiss: bool = True) -> None:
        """Select private storage for one model fingerprint without loading native indexes yet."""
        self.root = root / hashlib.sha256(model_id.encode()).hexdigest()
        self.model_id = model_id
        self.use_faiss = use_faiss
        self.loaded: Any = None
        self.signature: tuple = ()
        self.manifest: dict = {}
        self.directory: Path | None = None

    def _faiss(self) -> ModuleType | None:
        """Load the optional FAISS backend or select the correct streaming fallback."""
        if not self.use_faiss or importlib.util.find_spec("faiss") is None:
            return None
        try:
            import faiss

            faiss.omp_set_num_threads(2)
            return faiss
        except (ImportError, OSError):
            log.info("FAISS unavailable; using streaming cosine search")
            return None

    def ensure(
        self,
        source: Callable[[], Iterator[VectorRecord]],
        cancel: threading.Event,
        rebuild: bool = False,
    ) -> None:
        """Reuse a validated snapshot or rebuild it from the current authoritative vector records."""
        digest = hashlib.sha256()
        for record in source():
            check_cancel(cancel)
            digest.update(record.revision_bytes())
        revision = digest.hexdigest()
        if not rebuild and self._load(revision, cancel):
            return
        self.rebuild(source, cancel)
        if not self._load(self.manifest["revision"], cancel):
            raise OSError("Could not load semantic index; rebuild it")

    def _load(self, revision: str, cancel: threading.Event) -> bool:
        """Validate and load the selected generation before native index deserialization."""
        try:
            pointer = self.root / "current.json"
            if pointer.is_symlink() or pointer.stat().st_size > 65536:
                return False
            manifest = json.loads(pointer.read_text())
            if manifest["model_id"] != self.model_id or manifest["revision"] != revision:
                return False
            if (
                type(manifest.get("count")) is not int
                or manifest["count"] < 0
                or type(manifest.get("dimensions")) is not int
                or not 0 <= manifest["dimensions"] <= 4096
                or (manifest["count"] > 0 and manifest["dimensions"] == 0)
            ):
                return False
            generation = manifest["generation"]
            if not re.fullmatch(r"gen-[0-9a-f]{32}", generation):
                return False
            directory = self.root / generation
            if directory.is_symlink():
                return False
            vectors = directory / "vectors.jsonl"
            index_path = directory / "index.faiss"
            signature = (
                pointer.stat().st_mtime_ns,
                vectors.stat().st_mtime_ns,
                vectors.stat().st_size,
                index_path.stat().st_mtime_ns if manifest.get("faiss_digest") else None,
            )
            if self.signature == signature and self.manifest.get("revision") == revision:
                return True
            if vectors.is_symlink() or file_digest(vectors, cancel) != manifest["vectors_digest"]:
                return False
            faiss = self._faiss()
            loaded = None
            if faiss is not None and manifest.get("faiss_digest"):
                if (
                    index_path.is_symlink()
                    or file_digest(index_path, cancel) != manifest["faiss_digest"]
                ):
                    return False
                loaded = faiss.read_index(str(index_path))
                if loaded.d != manifest["dimensions"] or loaded.ntotal != manifest["count"]:
                    return False
            self.directory, self.loaded = directory, loaded
            self.signature, self.manifest = signature, manifest
            return True
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):
            return False

    def rebuild(
        self, source: Callable[[], Iterator[VectorRecord]], cancel: threading.Event
    ) -> None:
        """Rebuild the persistent vector snapshot from authoritative saved embeddings."""
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.root.chmod(0o700)
        with (self.root / ".build.lock").open("a") as lock:
            while True:
                check_cancel(cancel)
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    cancel.wait(0.1)
            try:
                self._build(source, cancel)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _build(self, source: Callable[[], Iterator[VectorRecord]], cancel: threading.Event) -> None:
        """Stage a bounded vector generation and atomically publish its validated manifest."""
        faiss = self._faiss()
        index = None
        dimension = count = 0
        revision = hashlib.sha256()
        with tempfile.TemporaryDirectory(prefix=".build-", dir=self.root) as temporary:
            staging = Path(temporary)
            vectors = staging / "vectors.jsonl"
            batch_vectors: list[tuple[float, ...]] = []
            batch_ids: list[int] = []

            def flush() -> None:
                """Write the bounded vector batch before continuing generation construction."""
                if index is not None and batch_ids:
                    import numpy as np

                    index.add_with_ids(
                        np.asarray(batch_vectors, dtype="float32"),
                        np.asarray(batch_ids, dtype="int64"),
                    )
                batch_vectors.clear()
                batch_ids.clear()

            with vectors.open("w") as output:
                for record in source():
                    check_cancel(cancel)
                    if file_digest(Path(record.path), cancel) != record.digest:
                        raise ValueError(
                            "Embedding file is corrupt; run Index library to repair it"
                        )
                    vector = read_embedding(record.path)
                    if dimension == 0:
                        dimension = len(vector)
                        if faiss is not None:
                            index = faiss.IndexIDMap2(faiss.IndexFlatIP(dimension))
                    if len(vector) != dimension or record.dimensions != dimension:
                        raise ValueError("Incompatible embedding dimensions in model index")
                    output.write(json.dumps([record.photo_id, vector]) + "\n")
                    revision.update(record.revision_bytes())
                    batch_vectors.append(vector)
                    batch_ids.append(record.photo_id)
                    count += 1
                    if len(batch_ids) == 256:
                        flush()
                flush()
            vectors.chmod(0o600)
            manifest = dict(
                model_id=self.model_id,
                revision=revision.hexdigest(),
                dimensions=dimension,
                count=count,
                vectors_digest=file_digest(vectors, cancel),
                faiss_digest="",
            )
            if index is not None:
                assert faiss is not None
                faiss.write_index(index, str(staging / "index.faiss"))
                (staging / "index.faiss").chmod(0o600)
                manifest["faiss_digest"] = file_digest(staging / "index.faiss", cancel)
            check_cancel(cancel)
            generation = "gen-" + uuid.uuid4().hex
            destination = self.root / generation
            staging.rename(destination)
            pointer = self.root / (".pointer-" + uuid.uuid4().hex)
            try:
                check_cancel(cancel)
                manifest["generation"] = generation
                pointer.write_text(json.dumps(manifest))
                pointer.chmod(0o600)
                pointer.replace(self.root / "current.json")
            except BaseException:
                shutil.rmtree(destination, ignore_errors=True)
                pointer.unlink(missing_ok=True)
                raise
            self.manifest = manifest
            self.signature = ()
            for old in self.root.glob("gen-*"):
                if old != destination and old.is_dir() and not old.is_symlink():
                    shutil.rmtree(old, ignore_errors=True)

    def search(
        self,
        query: tuple[float, ...],
        limit: int,
        cancel: threading.Event,
        allowed: set[int] | None = None,
        *,
        include_vector: Callable[[Sequence[float]], bool] | None = None,
    ) -> list[SearchHit]:
        """Retrieve relevance estimates with optional photo ID and embedding filters."""
        if not 1 <= limit <= 1000:
            raise ValueError("Result limit must be 1–1000")
        query = normalize(query)
        if self.manifest.get("count", 0) == 0 or allowed == set():
            return []
        if len(query) != self.manifest["dimensions"]:
            raise ValueError("Text and image encoders have incompatible dimensions")
        if self.loaded is not None:
            import numpy as np

            size = min(self.loaded.ntotal, max(64, limit * 2))
            while True:
                check_cancel(cancel)
                scores, ids = self.loaded.search(np.asarray([query], dtype="float32"), size)
                hits = [
                    SearchHit(int(pid), float(score))
                    for score, pid in zip(scores[0], ids[0], strict=True)
                    if pid >= 0 and (allowed is None or int(pid) in allowed)
                ]
                if include_vector is not None:
                    matches = []
                    for hit in hits:
                        check_cancel(cancel)
                        if include_vector(self.loaded.reconstruct(hit.photo_id).tolist()):
                            matches.append(hit)
                    hits = matches
                if len(hits) >= limit or size == self.loaded.ntotal:
                    return sorted(hits, key=lambda hit: (-hit.score, hit.photo_id))[:limit]
                size = min(self.loaded.ntotal, size * 2)
        heap: list[tuple[float, int]] = []
        if self.directory is None:
            raise ValueError("Semantic index is not loaded")
        with (self.directory / "vectors.jsonl").open() as stream:
            for line in stream:
                check_cancel(cancel)
                photo_id, vector = json.loads(line)
                if allowed is not None and photo_id not in allowed:
                    continue
                if include_vector is not None and not include_vector(vector):
                    continue
                entry = (cosine(query, vector), -photo_id)
                if len(heap) < limit:
                    heapq.heappush(heap, entry)
                elif entry > heap[0]:
                    heapq.heapreplace(heap, entry)
        return [SearchHit(-pid, score) for score, pid in sorted(heap, reverse=True)]

    def vectors_for(self, ids: set[int], cancel: threading.Event) -> dict[int, tuple[float, ...]]:
        """Read requested vectors from the currently verified snapshot for reranking."""
        vectors: dict[int, tuple[float, ...]] = {}
        if not ids or self.directory is None:
            return vectors
        if self.loaded is not None:
            for photo_id in ids:
                check_cancel(cancel)
                vectors[photo_id] = normalize(self.loaded.reconstruct(photo_id).tolist())
            return vectors
        with (self.directory / "vectors.jsonl").open() as stream:
            for line in stream:
                check_cancel(cancel)
                photo_id, vector = json.loads(line)
                if photo_id in ids:
                    vectors[photo_id] = tuple(vector)
                    if len(vectors) == len(ids):
                        break
        return vectors
