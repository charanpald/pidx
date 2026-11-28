"""Provide clustering operations for the local photo catalog."""

from __future__ import annotations

import json
import math
import threading
from array import array
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import batched
from operator import mul
from pathlib import Path


def normalize(values: Sequence[float]) -> tuple[float, ...]:
    """Validate finite nonzero embeddings and return a unit-length vector."""
    if not values or len(values) > 4096 or not all(math.isfinite(v) for v in values):
        raise ValueError("Invalid face embedding")
    norm = math.sqrt(sum(v * v for v in values))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError("Face embedding has zero/invalid norm")
    return tuple(v / norm for v in values)


def read_embedding(path: str) -> tuple[float, ...]:
    """Read a private external vector and reject invalid embedding contents."""
    return normalize(json.loads(Path(path).read_text()))


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """Return normalized cosine similarity for compatible embedding dimensions."""
    if len(left) != len(right):
        return -1.0
    return sum(map(mul, left, right))


@dataclass(frozen=True)
class FaceRepresentative:
    """Identify the oldest eligible detection representing one person and model."""

    id: int
    person_id: int
    path: str


class FaceScorer:
    """Score fixed representatives with bounded vector storage and exact tie handling."""

    def __init__(self, read: Callable[[str], tuple[float, ...]]) -> None:
        """Bind the validated vector reader and optionally enable the native scoring path."""
        self.read = read
        self.vectors: dict[str, array[float]] = {}
        self.remaining_components = 8_388_608  # At most 64 MiB of cached float64 data.
        try:
            import numpy
        except ImportError:
            self.numpy = None
        else:
            self.numpy = numpy

    def embedding(self, path: str) -> array[float]:
        """Read a unit vector and retain it for this pass if the memory budget allows."""
        vector = self.vectors.get(path)
        if vector is None:
            vector = array("d", self.read(path))
            if len(self.vectors) < 16_384 and len(vector) <= self.remaining_components:
                self.vectors[path] = vector
                self.remaining_components -= len(vector)
        return vector

    def closest(
        self,
        vector: array[float],
        candidates: Iterable[FaceRepresentative],
        excluded: set[int],
        threshold: float,
        cancel: threading.Event,
    ) -> int | None:
        """Return the exact best eligible person, preferring the larger face ID on ties."""
        best: FaceRepresentative | None = None
        best_score = threshold
        for batch in batched((face for face in candidates if face.person_id not in excluded), 256):
            if cancel.is_set():
                return None
            compatible = [
                (face, value)
                for face in batch
                if len(value := self.embedding(face.path)) == len(vector)
            ]
            for face, value in self.shortlist(vector, compatible, best_score):
                score = cosine(vector, value)
                if score > best_score or (
                    score == best_score and (best is None or face.id > best.id)
                ):
                    best, best_score = face, score
        return best.person_id if best else None

    def shortlist(
        self,
        vector: array[float],
        candidates: list[tuple[FaceRepresentative, array[float]]],
        threshold: float,
    ) -> Iterable[tuple[FaceRepresentative, array[float]]]:
        """Keep all candidates that might win after recomputing float64 dot products exactly as before."""
        np = self.numpy
        if np is None or not candidates:
            return candidates
        matrix = np.asarray([value for _, value in candidates], dtype=np.float64)
        scores = np.einsum("ij,j->i", matrix, np.asarray(vector), optimize=False)
        # Normalized vectors of at most 4096 components have absolute dot product
        # rounding error below 1e-12. Allow twice that to compare two scores.
        cutoff = max(threshold, float(scores.max())) - 2e-12
        return (candidates[int(i)] for i in np.flatnonzero(scores >= cutoff))
