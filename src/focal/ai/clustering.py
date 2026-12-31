"""Provide clustering operations for the local photo catalog."""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from heapq import nlargest
from operator import mul
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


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
class CaptureContext:
    """Carry optional capture day and GPS coordinates in radians for face matching."""

    day: int | None
    gps: tuple[float, float] | None

    @classmethod
    def from_metadata(
        cls, capture: str, metadata: str, latitude: float | None, longitude: float | None
    ) -> CaptureContext:
        """Read capture day and GPS, ignoring the scanner's file-time fallback."""
        day = None
        if "File modification time (no valid EXIF capture date)" not in metadata:
            try:
                day = date.fromisoformat(capture[:10].replace(":", "-")).toordinal()
            except ValueError:
                pass
        gps = None
        if latitude is not None and longitude is not None:
            if -90 <= latitude <= 90 and -180 <= longitude <= 180:
                gps = (math.radians(latitude), math.radians(longitude))
        return cls(day, gps)

    def bonus(self, other: CaptureContext) -> float:
        """Favor captures within seven days or five kilometers by at most 0.04 total."""
        bonus = 0.0
        if self.day is not None and other.day is not None:
            bonus += 0.02 * max(0.0, 1 - abs(self.day - other.day) / 7)
        if self.gps is not None and other.gps is not None:
            lat, lon = self.gps
            other_lat, other_lon = other.gps
            haversine = (
                math.sin((lat - other_lat) / 2) ** 2
                + math.cos(lat) * math.cos(other_lat) * math.sin((lon - other_lon) / 2) ** 2
            )
            distance_km = 12742 * math.asin(math.sqrt(min(1, haversine)))
            bonus += 0.02 * max(0.0, 1 - distance_km / 5)
        return bonus


@dataclass(frozen=True)
class FaceRepresentative:
    """Identify one example detection of a person in a compatible model space."""

    id: int
    person_id: int
    photo_id: int
    path: str
    context: CaptureContext


@dataclass
class RepresentativeBlock:
    """Hold up to 256 compatible representatives and their optional native scoring matrix."""

    faces: list[FaceRepresentative]
    matrix: NDArray[np.float64] | None


class FaceScorer:
    """Cluster one model with an incrementally updated blockwise cosine search."""

    block_size = 256
    max_examples = 4
    ambiguity_margin = 0.025

    def __init__(self) -> None:
        """Initialize optional NumPy acceleration and bounded per-model matrix storage."""
        self.blocks: dict[int, list[RepresentativeBlock]] = {}
        self.slots: dict[tuple[int, int], list[tuple[int, int]]] = {}
        self.remaining_bytes = 64 * 1024 * 1024
        try:
            import numpy
        except ImportError:
            self.numpy = None
        else:
            self.numpy = numpy

    def add(
        self, face: FaceRepresentative, vector: tuple[float, ...], minimum_anchor: float
    ) -> None:
        """Keep varied examples from separate photos, using a strong anchor for unlocked faces."""
        dimension = len(vector)
        blocks = self.blocks.setdefault(dimension, [])
        slots = self.slots.setdefault((face.person_id, dimension), [])
        if len(slots) == self.max_examples:
            return
        for index, (block_id, row) in enumerate(slots):
            block = blocks[block_id]
            example = block.faces[row]
            if face.photo_id == example.photo_id:
                return
            similarity = cosine(
                vector,
                (
                    block.matrix[row].tolist()
                    if block.matrix is not None
                    else read_embedding(example.path)
                ),
            )
            if similarity >= 0.96 or (index == 0 and similarity < minimum_anchor):
                return

        if not blocks or len(blocks[-1].faces) == self.block_size:
            matrix = None
            size = self.block_size * dimension * 8
            if self.numpy is not None and size <= self.remaining_bytes:
                matrix = self.numpy.empty((self.block_size, dimension), dtype=self.numpy.float64)
                self.remaining_bytes -= size
            blocks.append(RepresentativeBlock([], matrix))
        block = blocks[-1]
        row = len(block.faces)
        slots.append((len(blocks) - 1, row))
        block.faces.append(face)
        if block.matrix is not None:
            block.matrix[row] = vector

    def closest(
        self,
        vector: tuple[float, ...],
        context: CaptureContext,
        excluded: set[int],
        threshold: float,
        cancel: threading.Event,
    ) -> FaceRepresentative | None:
        """Choose a clear winner among distinct identities that clear the raw cosine floor."""
        candidates: dict[int, tuple[float, int, FaceRepresentative]] = {}
        dimension = len(vector)
        np = self.numpy
        query = np.asarray(vector) if np is not None else None
        blocked_rows: dict[int, list[int]] = {}
        for person_id in excluded:
            for block_id, row in self.slots.get((person_id, dimension), ()):
                blocked_rows.setdefault(block_id, []).append(row)

        for block_id, block in enumerate(self.blocks.get(dimension, ())):
            if cancel.is_set():
                return None
            matrix = block.matrix
            if matrix is not None and np is not None and query is not None:
                scores = np.einsum("ij,j->i", matrix[: len(block.faces)], query, optimize=False)
                scores[blocked_rows.get(block_id, [])] = -2.0
                # Keep runners-up for the ambiguity check and account for dot-product rounding.
                rows: Iterable[int] = (int(i) for i in np.flatnonzero(scores >= threshold - 2e-12))
            else:
                rows = range(len(block.faces))
            for row in rows:
                face = block.faces[row]
                if face.person_id in excluded:
                    continue
                raw = cosine(
                    vector,
                    matrix[row].tolist() if matrix is not None else read_embedding(face.path),
                )
                if raw < threshold:
                    continue
                score = raw + context.bonus(face.context), face.id
                previous = candidates.get(face.person_id)
                if previous is None or score > previous[:2]:
                    candidates[face.person_id] = (*score, face)
        leaders = nlargest(2, candidates.values(), key=lambda candidate: candidate[:2])
        if not leaders or (
            len(leaders) == 2 and leaders[0][0] - leaders[1][0] < self.ambiguity_margin
        ):
            return None
        return leaders[0][2]
