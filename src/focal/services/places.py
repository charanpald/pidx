"""List populated places represented in the visible geotagged catalog."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import func, select

from focal.core.gazetteer import gazetteer
from focal.database.store import Photo, Store, visible_photo


@dataclass(frozen=True)
class PlaceGroup:
    """Describe a locality with its GeoNames ID, name, country code and visible photo count."""

    id: int
    name: str
    count: int
    country: str


class PlacesService:
    """Aggregate current geotagged photos using the same locality resolver as photo browsing."""

    def __init__(self, store: Store) -> None:
        """Bind place groups to the injected catalog."""
        self.store = store

    def groups(self) -> list[PlaceGroup]:
        """Return named groups sorted by locality, followed by any unmatched coordinates."""
        locality = func.pidx_place(Photo.latitude, Photo.longitude)
        statement = (
            select(locality, func.count(Photo.id))
            .where(visible_photo(), Photo.latitude.is_not(None), Photo.longitude.is_not(None))
            .group_by(locality)
        )
        with self.store.session() as session:
            counts = [(key, count) for key, count in session.execute(statement) if key is not None]
        if not counts:
            return []
        places = gazetteer()
        return sorted(
            (
                PlaceGroup(key, places.names[key], count, places.countries[key])
                for key, count in counts
            ),
            key=lambda group: (group.id == 0, group.name.casefold(), group.id),
        )
