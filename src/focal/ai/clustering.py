"""Provide clustering operations for the local photo catalog."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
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
