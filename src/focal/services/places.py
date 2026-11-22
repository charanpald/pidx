"""Provide places operations for the local photo catalog."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import func, select

from focal.database.store import Photo, Store


@dataclass(frozen=True)
class LocationCluster:
    """Describe a geotagged group and the bounds used for photo filtering."""

    latitude: float
    longitude: float
    count: int
    bounds: tuple[float, float, float, float]


def project(latitude: float, longitude: float) -> tuple[float, float]:
    """Equirectangular projection preserves all latitudes without network tiles."""
    return longitude, -latitude


def unproject(x: float, y: float) -> tuple[float, float]:
    """Convert map coordinates into clamped latitude and longitude."""
    return max(-90, min(90, -y)), max(-180, min(180, x))


class PlacesService:
    """Aggregate current geotagged photos for offline map browsing."""

    def __init__(self, store: Store) -> None:
        """Bind offline location aggregation to current catalog visibility."""
        self.store = store

    def clusters(
        self, bounds: tuple[float, float, float, float], step: float
    ) -> list[LocationCluster]:
        """Aggregate visible geotagged photos into bounded viewport location groups."""
        if not 0.01 <= step <= 45:
            raise ValueError("Invalid map resolution")
        south, west, north, east = bounds
        statement = (
            select(
                func.avg(Photo.latitude),
                func.avg(Photo.longitude),
                func.count(Photo.id),
                func.min(Photo.latitude),
                func.min(Photo.longitude),
                func.max(Photo.latitude),
                func.max(Photo.longitude),
            )
            .where(
                Photo.missing.is_(False),
                Photo.trashed.is_(False),
                Photo.latitude.between(south, north),
                Photo.longitude.between(west, east),
            )
            .group_by(func.floor(Photo.latitude / step), func.floor(Photo.longitude / step))
            .limit(5000)
        )
        with self.store.session() as session:
            return [
                LocationCluster(lat, lon, count, (minlat, minlon, maxlat, maxlon))
                for lat, lon, count, minlat, minlon, maxlat, maxlon in session.execute(statement)
            ]
