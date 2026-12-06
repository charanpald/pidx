"""Resolve photo GPS coordinates against bundled GeoNames populated places."""

from __future__ import annotations

import gzip
import math
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache, lru_cache
from importlib.resources import files
from itertools import product

WORLD_BOUNDS = (-90.0, -180.0, 90.0, 180.0)
# Cell width equals the chord distance for a 30 km great-circle radius.
_RADIUS = 2 * math.sin(30 / (2 * 6371))
_NEIGHBORS = tuple(product((-1, 0, 1), repeat=3))


@dataclass(frozen=True, slots=True)
class Locality:
    """Store unit-sphere coordinates for a GeoNames ID."""

    id: int
    x: float
    y: float
    z: float
    population: int


def _point(latitude: float, longitude: float) -> tuple[float, float, float]:
    """Convert WGS84 angles in degrees to a point on the unit sphere."""
    lat, lon = math.radians(latitude), math.radians(longitude)
    return math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)


def _cell(x: float, y: float, z: float) -> tuple[int, int, int]:
    """Index points so a radius search only needs the current cell and its neighbors."""
    return math.floor(x / _RADIUS), math.floor(y / _RADIUS), math.floor(z / _RADIUS)


@dataclass(slots=True)
class Gazetteer:
    """Index immutable bundled localities by ID and spatial cell."""

    names: dict[int, str]
    countries: dict[int, str]
    cells: dict[tuple[int, int, int], list[Locality]]

    def nearby(self, x: float, y: float, z: float) -> Iterator[tuple[Locality, float]]:
        """Yield localities within 30 km with their squared chord distances."""
        cx, cy, cz = _cell(x, y, z)
        for dx, dy, dz in _NEIGHBORS:
            for locality in self.cells.get((cx + dx, cy + dy, cz + dz), ()):
                distance = (x - locality.x) ** 2 + (y - locality.y) ** 2 + (z - locality.z) ** 2
                if distance <= _RADIUS**2:
                    yield locality, distance

    def nearest(self, latitude: float, longitude: float) -> int:
        """Resolve GPS to a city or town, or zero when no locality is within 30 km."""
        closest = min(
            self.nearby(*_point(latitude, longitude)),
            key=lambda pair: (pair[1], pair[0].id),
            default=None,
        )
        if closest is None:
            return 0
        locality = closest[0]
        # Approximate the urban footprint from population, capped at 16 km.
        # Compare locality centers so every photo in a satellite maps to the same city.
        hub = min(
            (
                (-candidate.population, distance, candidate.id)
                for candidate, distance in self.nearby(locality.x, locality.y, locality.z)
                if candidate.population >= max(25_000, 10 * locality.population)
                and self.countries[candidate.id] == self.countries[locality.id]
                and distance <= (min(16, math.sqrt(candidate.population / 12_000)) / 6371) ** 2
            ),
            default=None,
        )
        return hub[2] if hub else locality.id


@cache
def gazetteer() -> Gazetteer:
    """Load and index the bundled gazetteer lazily on first use by a catalog worker."""
    cells: dict[tuple[int, int, int], list[Locality]] = {}
    names = {0: "Outlying locations"}
    countries = {0: ""}
    resource = files("focal").joinpath("resources/places.tsv.gz")
    with resource.open("rb") as source, gzip.open(source, "rt", encoding="utf-8") as lines:
        for line in lines:
            key, city, region, country, lat, lon, population = line.rstrip("\n").split("\t")
            locality_id = int(key)
            name = ", ".join(dict.fromkeys(part for part in (city, region) if part))
            x, y, z = _point(float(lat), float(lon))
            locality = Locality(locality_id, x, y, z, int(population))
            names[locality_id] = name
            countries[locality_id] = country
            cells.setdefault(_cell(x, y, z), []).append(locality)
    return Gazetteer(names, countries, cells)


@lru_cache(maxsize=16_384)
def place_id(latitude: float | None, longitude: float | None) -> int | None:
    """Resolve valid GPS locally, memoizing repeated photo coordinates for SQL queries."""
    if latitude is None or longitude is None:
        return None
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        return None
    return gazetteer().nearest(latitude, longitude)
