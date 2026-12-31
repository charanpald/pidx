"""Apply non-destructive organization and expose paginated catalog collections."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from sqlalchemy import case, delete, func, select, update

from focal.core.search import SearchFilters
from focal.database.store import (
    Album,
    AlbumMember,
    BackgroundJob,
    Folder,
    Photo,
    Store,
    recoverable_trash,
    visible_photo,
)
from focal.services.tags import valid_name


@dataclass(frozen=True)
class Collection:
    """Describe a paginated library group and the SQL filters used to browse its photos."""

    key: str
    title: str
    count: int
    filters: SearchFilters


@dataclass(frozen=True)
class LibraryStatistics:
    """Count available media and their indexed bytes alongside catalog organization and Trash."""

    photos: int
    videos: int
    favorites: int
    indexed_bytes: int
    folders: int
    albums: int
    missing: int
    trashed: int


def batches(values: list[int], size: int = 500) -> Iterable[list[int]]:
    """Yield bounded ID batches to respect SQLite parameter limits."""
    for start in range(0, len(values), size):
        yield values[start : start + size]


class LibraryService:
    """Apply catalog-only favorites, memberships, and recoverable Trash."""

    def __init__(self, store: Store) -> None:
        """Bind non-destructive batch organization to the injected catalog."""
        self.store = store

    def statistics(self) -> LibraryStatistics:
        """Read a single catalog snapshot without opening the original files."""
        available = visible_photo()
        statement = select(
            func.count().filter(available, Photo.is_video.is_(False)),
            func.count().filter(available, Photo.is_video.is_(True)),
            func.count().filter(available, Photo.favorite.is_(True)),
            func.coalesce(func.sum(Photo.size).filter(available), 0),
            select(func.count()).select_from(Folder).scalar_subquery(),
            select(func.count()).select_from(Album).scalar_subquery(),
            func.count().filter(Photo.missing.is_(True), Photo.trashed.is_(False)),
            func.count().filter(recoverable_trash()),
        ).select_from(Photo)
        with self.store.session() as session:
            return LibraryStatistics(*session.execute(statement).one())

    def albums(self, offset: int = 0, limit: int = 100) -> list[Collection]:
        """Return virtual album membership and visible-photo counts from the catalog."""
        statement = (
            select(
                Album.id,
                Album.name,
                func.sum(case(((Photo.missing.is_(False) & Photo.trashed.is_(False)), 1), else_=0)),
            )
            .outerjoin(AlbumMember, AlbumMember.album_id == Album.id)
            .outerjoin(Photo, Photo.id == AlbumMember.photo_id)
            .group_by(Album.id)
            .order_by(Album.key)
            .offset(offset)
            .limit(limit)
        )
        with self.store.session() as session:
            return [
                Collection(str(pid), name, int(count or 0), SearchFilters(album=name))
                for pid, name, count in session.execute(statement)
            ]

    def create_album(self, name: str) -> int:
        """Create or reuse a normalized virtual album without touching original files."""
        name = valid_name(name)
        with self.store.session.begin() as session:
            existing = session.scalar(select(Album).where(Album.key == name.casefold()))
            if existing is not None:
                return existing.id
            album = Album(name=name, key=name.casefold())
            session.add(album)
            session.flush()
            return album.id

    def rename_album(self, album_id: int, name: str) -> None:
        """Rename an existing virtual album while rejecting normalized-name collisions."""
        name = valid_name(name)
        with self.store.session.begin() as session:
            album = session.get(Album, album_id)
            if album is None:
                raise ValueError("Album no longer exists")
            collision = session.scalar(
                select(Album.id).where(Album.key == name.casefold(), Album.id != album_id)
            )
            if collision:
                raise ValueError("An album with this name already exists")
            album.name, album.key = name, name.casefold()

    def delete_album(self, album_id: int) -> None:
        """Remove a virtual album and its memberships while retaining all photos."""
        with self.store.session.begin() as session:
            session.execute(delete(AlbumMember).where(AlbumMember.album_id == album_id))
            session.execute(delete(Album).where(Album.id == album_id))

    def assign_album(self, photo_ids: list[int], album_id: int, add: bool = True) -> None:
        """Idempotently add or remove photo memberships in bounded catalog batches."""
        with self.store.session.begin() as session:
            if session.get(Album, album_id) is None:
                raise ValueError("Album no longer exists")
            for ids in batches(list(set(photo_ids))):
                if add:
                    # SQLite upsert keeps repeated assignments idempotent.
                    session.connection().exec_driver_sql(
                        "INSERT OR IGNORE INTO album_members (photo_id,album_id) SELECT id,? FROM photos WHERE id IN ("
                        + ",".join("?" for _ in ids)
                        + ")",
                        (album_id, *ids),
                    )
                else:
                    session.execute(
                        delete(AlbumMember).where(
                            AlbumMember.photo_id.in_(ids), AlbumMember.album_id == album_id
                        )
                    )

    def timeline(
        self,
        unit: str = "Month",
        offset: int = 0,
        limit: int = 100,
        *,
        years: tuple[str, ...] | None = None,
    ) -> list[Collection]:
        """Page capture-time groups, optionally restricted to the given capture years."""
        length = {"Year": 4, "Month": 7, "Day": 10}[unit]
        prefix = func.substr(Photo.capture, 1, length)
        statement = (
            select(prefix, func.count(Photo.id))
            .where(Photo.missing.is_(False), Photo.trashed.is_(False))
            .group_by(prefix)
            .order_by(prefix.desc())
            .offset(offset)
            .limit(limit)
        )
        if years is not None:
            statement = statement.where(func.substr(Photo.capture, 1, 4).in_(years))
        with self.store.session() as session:
            return [
                Collection(
                    value,
                    value.replace(":", "-") if value else "Unknown capture date",
                    count,
                    SearchFilters(capture_prefix=value),
                )
                for value, count in session.execute(statement)
            ]

    def trash(self, photo_ids: list[int], trashed: bool = True) -> None:
        """Move selected records into recoverable catalog Trash without deleting files."""
        with self.store.session.begin() as session:
            for ids in batches(list(set(photo_ids))):
                session.execute(
                    update(Photo)
                    .where(Photo.id.in_(ids), Photo.trash_emptied.is_(False))
                    .values(trashed=trashed)
                )

    def trash_all(self) -> int:
        """Move every untrashed record, including missing photos, to Trash in one transaction."""
        with self.store.session.begin() as session:
            result = session.connection().execute(
                update(Photo).where(Photo.trashed.is_(False)).values(trashed=True)
            )
            return result.rowcount

    def restore_all(self) -> None:
        """Restore every trashed catalog record while preserving its edits and missing status."""
        with self.store.session.begin() as session:
            session.execute(update(Photo).where(recoverable_trash()).values(trashed=False))

    def empty_trash(self) -> None:
        """Retire recoverable Trash entries while retaining originals and catalog edits."""
        with self.store.session.begin() as session:
            session.execute(update(Photo).where(recoverable_trash()).values(trash_emptied=True))

    def favorite(self, photo_ids: list[int]) -> None:
        """Toggle the catalog favorite state without changing original metadata."""
        with self.store.session.begin() as session:
            for ids in batches(list(set(photo_ids))):
                session.execute(
                    update(Photo).where(Photo.id.in_(ids)).values(favorite=~Photo.favorite)
                )

    def remove_folder(self, path: str) -> bool:
        """Remove a watched root and return whether any saved roots remain."""
        with self.store.session.begin() as session:
            session.execute(delete(Folder).where(Folder.path == path))
            session.execute(
                update(BackgroundJob)
                .where(
                    BackgroundJob.kind == "scan",
                    BackgroundJob.key == path,
                    BackgroundJob.state == "queued",
                )
                .values(state="cancelled", message="Library folder was removed")
            )
            return session.scalar(select(Folder.path).limit(1)) is not None
