"""Rank photos for visual appeal and variety using paired local CLIP embeddings."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass

from focal.ai.clustering import cosine, normalize
from focal.ai.embeddings import EmbeddingProvider
from focal.ai.vector_index import SearchHit, check_cancel

_POSITIVE = (
    "a visually striking photograph",
    "a beautifully composed photograph",
    "a photograph with compelling light and a clear subject",
)
_NEGATIVE = (
    "a visually unremarkable photograph",
    "a poorly composed photograph",
    "a blurry, poorly lit photograph",
)
_TEXT_HEAVY = (
    "a forwarded holiday greeting card with large blocks of text",
    "a poster or announcement dominated by lettering and typography",
    "a screenshot or document with writing covering most of the image",
)
_PHOTOGRAPHIC = (
    "a natural camera photograph of people or scenery without text overlays",
    "an everyday photograph with at most a small incidental sign or some text",
    "a candid photograph whose subjects and surroundings fill the frame",
)
_TEXT_MARGIN = 0.03


@dataclass(frozen=True)
class ExploreResult:
    """Carry a completed ranking and an optional reason for using CPU fallback."""

    hits: list[SearchHit]
    fallback_reason: str = ""


def prompt_contrast(
    positive: list[tuple[float, ...]], negative: list[tuple[float, ...]]
) -> tuple[float, ...]:
    """Subtract the mean negative prompt embedding from the mean positive embedding."""
    return tuple(
        sum(good) / len(positive) - sum(poor) / len(negative)
        for good, poor in zip(zip(*positive, strict=True), zip(*negative, strict=True), strict=True)
    )


def explore_queries(provider: EmbeddingProvider) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Encode appeal and text-heavy comparisons using the same paired local text encoder."""
    prompts = [*_POSITIVE, *_NEGATIVE, *_TEXT_HEAVY, *_PHOTOGRAPHIC]
    vectors = [normalize(vector) for vector in provider.encode_text(prompts)]
    if len(vectors) != len(prompts):
        raise ValueError("Text encoder returned the wrong number of Explore embeddings")
    appeal_end = len(_POSITIVE) + len(_NEGATIVE)
    text_end = appeal_end + len(_TEXT_HEAVY)
    appeal = normalize(
        prompt_contrast(vectors[: len(_POSITIVE)], vectors[len(_POSITIVE) : appeal_end])
    )
    text = prompt_contrast(vectors[appeal_end:text_end], vectors[text_end:])
    if len(appeal) != len(text):
        raise ValueError("Text encoder returned incompatible Explore embedding dimensions")
    return appeal, text


def include_explore_vector(text_contrast: tuple[float, ...], vector: Sequence[float]) -> bool:
    """Allow images unless the text-heavy prompts win by a clear mean cosine margin."""
    return cosine(text_contrast, vector) <= _TEXT_MARGIN


def diversify(
    hits: list[SearchHit],
    vectors: dict[int, tuple[float, ...]],
    limit: int,
    cancel: threading.Event,
) -> list[SearchHit]:
    """Retain appeal order where possible and defer shots similar to those already selected."""
    candidates = [hit for hit in hits if hit.photo_id in vectors]
    embeddings = [vectors[hit.photo_id] for hit in candidates]
    try:
        import numpy as np
    except ImportError:
        matrix = None
    else:
        matrix = np.asarray(embeddings, dtype=np.float32)
    remaining = list(range(len(candidates)))
    scores = [hit.score for hit in candidates]
    nearest = [0.0] * len(candidates)
    ranked: list[SearchHit] = []

    def priority(index: int) -> tuple[bool, float]:
        """Prefer distinct shots, then balance appeal with softer similarity differences."""
        similarity = nearest[index]
        penalty = 0.30 * max(0.0, (min(1.0, similarity) - 0.82) / 0.18)
        return similarity < 0.97, scores[index] - penalty

    while remaining and len(ranked) < limit:
        check_cancel(cancel)
        best = max(remaining, key=priority)
        ranked.append(candidates[best])
        remaining.remove(best)
        if matrix is not None:
            similarities = np.einsum("ij,j->i", matrix, matrix[best], optimize=False)
            pairs = ((index, float(similarities[index])) for index in remaining)
        else:
            pairs = ((index, cosine(embeddings[index], embeddings[best])) for index in remaining)
        for index, similarity in pairs:
            nearest[index] = max(nearest[index], similarity)
    return ranked
