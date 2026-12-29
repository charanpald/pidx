"""User organization is authoritative and survives AI reprocessing."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from focal.database.store import (
    Album,
    AlbumMember,
    Photo,
    PhotoTag,
    Store,
    Tag,
    current_autotag,
    visible_photo,
)


@dataclass(frozen=True)
class TagCard:
    """Present a tag name, provenance, review decision, and optional similarity estimate."""

    id: int
    name: str
    source: str
    status: str
    score: float | None


@dataclass(frozen=True)
class AutotagGroup:
    """Identify an AI tag and the number of browsable photos it matches."""

    id: int
    name: str
    count: int


def valid_name(name: str) -> str:
    """Normalize a nonempty tag or album name and enforce its length limit."""
    value = name.strip()
    if not value or len(value) > 100:
        raise ValueError("Enter a name of 1–100 characters")
    return value


class TagService:
    """Keep manual tags and reviewed decisions authoritative during AI reprocessing."""

    def __init__(self, store: Store) -> None:
        """Bind authoritative tag decisions and memberships to a local catalog."""
        self.store = store

    @staticmethod
    def suggest(
        session: Session,
        photo_id: int,
        checksum: str,
        model_id: str,
        suggestions: list[tuple[str, float]],
    ) -> None:
        # Replace only unreviewed AI suggestions. User decisions are never overwritten.
        """Replace only unreviewed AI tags, preserving manual tags and accepted or rejected decisions."""
        session.execute(
            delete(PhotoTag).where(
                PhotoTag.photo_id == photo_id,
                PhotoTag.source == "ai",
                PhotoTag.status == "suggested",
            )
        )
        for name, score in suggestions:
            name = valid_name(name)
            tag = session.scalar(select(Tag).where(Tag.key == name.casefold()))
            if tag is None:
                tag = Tag(name=name, key=name.casefold())
                session.add(tag)
                session.flush()
            if session.get(PhotoTag, (photo_id, tag.id)) is None:
                session.add(
                    PhotoTag(
                        photo_id=photo_id,
                        tag_id=tag.id,
                        source="ai",
                        status="suggested",
                        score=score,
                        model_id=model_id,
                        source_checksum=checksum,
                    )
                )

    def autotag_groups(self) -> list[AutotagGroup]:
        """List AI labels on visible photos, ordered by size and name."""
        photo_count = func.count(PhotoTag.photo_id)
        statement = (
            select(Tag.id, Tag.name, photo_count)
            .join(PhotoTag, PhotoTag.tag_id == Tag.id)
            .join(Photo, Photo.id == PhotoTag.photo_id)
            .where(visible_photo(), current_autotag())
            .group_by(Tag.id)
            .order_by(photo_count.desc(), Tag.key)
        )
        with self.store.session() as session:
            return [
                AutotagGroup(tag_id, name, count)
                for tag_id, name, count in session.execute(statement)
            ]

    def tags(self, photo_id: int, include_rejected: bool = False) -> list[TagCard]:
        """Return current tag cards, optionally including rejected decisions for explicit review."""
        statement = (
            select(Tag, PhotoTag)
            .join(PhotoTag)
            .join(Photo, Photo.id == PhotoTag.photo_id)
            .where(PhotoTag.photo_id == photo_id)
        )
        if not include_rejected:
            statement = statement.where(PhotoTag.status != "rejected")
        statement = statement.where(
            (PhotoTag.status != "suggested") | (PhotoTag.source_checksum == Photo.checksum)
        )
        with self.store.session() as session:
            return [
                TagCard(tag.id, tag.name, association.source, association.status, association.score)
                for tag, association in session.execute(statement.order_by(Tag.key))
            ]

    def add(self, photo_id: int, name: str) -> None:
        """Apply an accepted manual tag to one catalog item."""
        self.set_manual_tag([photo_id], name, accepted=True)

    def set_manual_tag(
        self, photo_ids: list[int], name: str, *, accepted: bool, images_only: bool = False
    ) -> None:
        """Apply a manual decision in one transaction, optionally skipping videos."""
        name = valid_name(name)
        if not photo_ids:
            return
        with self.store.session.begin() as session:
            tag = session.scalar(select(Tag).where(Tag.key == name.casefold()))
            if tag is None:
                tag = Tag(name=name, key=name.casefold())
                session.add(tag)
                session.flush()
            for photo_id in photo_ids:
                photo = session.get(Photo, photo_id)
                if photo is None:
                    raise ValueError("Catalog item no longer exists")
                if images_only and photo.is_video:
                    continue
                session.merge(
                    PhotoTag(
                        photo_id=photo_id,
                        tag_id=tag.id,
                        source="user",
                        status="accepted" if accepted else "rejected",
                        score=None,
                        model_id="",
                        source_checksum="",
                    )
                )

    def review(self, photo_id: int, tag_id: int, accepted: bool) -> None:
        """Persist an explicit accepted or rejected tag decision."""
        with self.store.session.begin() as session:
            tag = session.get(PhotoTag, (photo_id, tag_id))
            if tag is None:
                raise ValueError("Tag no longer exists")
            tag.status = "accepted" if accepted else "rejected"

    def albums(self, photo_id: int) -> list[tuple[int, str]]:
        """Return virtual album membership and visible-photo counts from the catalog."""
        with self.store.session() as session:
            statement = (
                select(Album.id, Album.name)
                .join(AlbumMember)
                .where(AlbumMember.photo_id == photo_id)
                .order_by(Album.key)
            )
            return [(int(row[0]), str(row[1])) for row in session.execute(statement)]

    def add_album(self, photo_id: int, name: str) -> None:
        """Add the selected photo to an existing or newly created virtual album."""
        name = valid_name(name)
        with self.store.session.begin() as session:
            if session.get(Photo, photo_id) is None:
                raise ValueError("Photo no longer exists")
            album = session.scalar(select(Album).where(Album.key == name.casefold()))
            if album is None:
                album = Album(name=name, key=name.casefold())
                session.add(album)
                session.flush()
            session.merge(AlbumMember(photo_id=photo_id, album_id=album.id))

    def remove_album(self, photo_id: int, album_id: int) -> None:
        """Remove album membership while retaining the photo and its other organization."""
        with self.store.session.begin() as session:
            session.execute(
                delete(AlbumMember).where(
                    AlbumMember.photo_id == photo_id, AlbumMember.album_id == album_id
                )
            )
