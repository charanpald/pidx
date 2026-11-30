"""Structured search constraints are independent of semantic relevance estimates."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class SearchFilters:
    """Describe structured catalog constraints independently of semantic relevance scores."""

    person: str = ""
    after: str = ""
    before: str = ""
    tags: tuple[str, ...] = ()
    favorites: bool = False
    camera: str = ""
    album: str = ""
    in_trash: bool = False
    minimum_rating: int = 0
    capture_prefix: str | None = None
    checksum: str = ""
    similar_group: int | None = None
    geo_bounds: tuple[float, float, float, float] | None = None
    autotag_id: int | None = None
    place_id: int | None = None

    def validate(self) -> None:
        """Reject configuration values outside supported ranges and required local-file constraints."""
        if type(self.minimum_rating) is not int or not 0 <= self.minimum_rating <= 5:
            raise ValueError("Rating must be between 0 and 5")
        if self.geo_bounds is not None:
            south, west, north, east = self.geo_bounds
            if (
                not all(math.isfinite(v) for v in self.geo_bounds)
                or not -90 <= south <= north <= 90
                or not -180 <= west <= 180
                or not -180 <= east <= 180
            ):
                raise ValueError("Invalid geographic bounds")
        for value in (self.after, self.before):
            if value:
                date.fromisoformat(value)
        if self.after and self.before and self.after > self.before:
            raise ValueError("The start date must not be later than the end date")
        if len(self.tags) > 30:
            raise ValueError("Use at most 30 tag filters")
