"""Provide tag review operations for the local photo catalog."""

from __future__ import annotations

from collections.abc import Callable

from PySide6 import QtWidgets
from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from focal.core.jobs import Job
from focal.services.tags import TagCard, TagService


class TagReview(QWidget):
    """Review AI suggestions and edit authoritative tags and album memberships."""

    def __init__(
        self, service: TagService, pool: QThreadPool, parent: QtWidgets.QWidget | None = None
    ) -> None:
        """Bind tag and membership review to the injected catalog service and worker pool."""
        super().__init__(parent)
        self.service, self.pool = service, pool
        self.photo_id: int | None = None
        self.jobs: set[Job] = set()
        self.generation = 0
        layout = QVBoxLayout(self)
        note = QLabel(
            "AI tags are suggestions, not proof of image contents. Only accepted tags are used by filters."
        )
        note.setWordWrap(True)
        note.setObjectName("tagReviewHint")
        layout.addWidget(note)
        self.tags = QListWidget()
        layout.addWidget(self.tags, 1)
        row = QHBoxLayout()
        for text, callback in [
            ("Add tag", self.add),
            ("Accept", lambda: self.review(True)),
            ("Remove", lambda: self.review(False)),
        ]:
            button = QPushButton(text)
            button.clicked.connect(callback)
            row.addWidget(button)
        layout.addLayout(row)
        self.removed = QCheckBox("Show removed tags")
        self.removed.toggled.connect(lambda _: self.refresh())
        layout.addWidget(self.removed)
        albums_heading = QLabel("Albums")
        albums_heading.setProperty("role", "sectionHeading")
        layout.addWidget(albums_heading)
        self.albums = QListWidget()
        self.albums.setMaximumHeight(120)
        layout.addWidget(self.albums)
        row = QHBoxLayout()
        add_album = QPushButton("Add to album…")
        add_album.clicked.connect(self.add_album)
        row.addWidget(add_album)
        remove_album = QPushButton("Remove membership")
        remove_album.clicked.connect(self.remove_album)
        row.addWidget(remove_album)
        layout.addLayout(row)

    def track(self, job: Job) -> None:
        """Retain worker references and connect completion, failure, and UI-state handlers."""
        self.jobs.add(job)
        job.signals.error.connect(
            lambda error: QMessageBox.warning(self, "Photo organization", error)
        )
        job.signals.finished.connect(lambda: self.jobs.discard(job))
        self.pool.start(job, 15)

    def set_photo(self, photo_id: int | None) -> None:
        """Clear obsolete review targets and load organization for the current photo."""
        self.photo_id = photo_id
        self.setEnabled(photo_id is not None)
        self.refresh()

    def refresh(self) -> None:
        """Refresh the current filtered catalog view asynchronously."""
        self.generation += 1
        generation, photo_id = self.generation, self.photo_id
        self.tags.clear()
        self.albums.clear()
        if photo_id is None:
            return
        include_removed = self.removed.isChecked()
        job = Job(
            lambda cancel, progress: (
                self.service.tags(photo_id, include_removed),
                self.service.albums(photo_id),
            )
        )

        def ready(result: tuple[list[TagCard], list[tuple[int, str]]]) -> None:
            """Apply a completed worker result only to the current view generation."""
            if generation != self.generation:
                return
            tags, albums = result
            for tag in tags:
                label = "Manual" if tag.source == "user" else "AI"
                score = f" · cosine {tag.score:.3f}" if tag.score is not None else ""
                item = QListWidgetItem(f"{tag.name}\n{label} · {tag.status}{score}")
                item.setData(Qt.ItemDataRole.UserRole, tag.id)
                self.tags.addItem(item)
            for album_id, name in albums:
                item = QListWidgetItem(name)
                item.setData(Qt.ItemDataRole.UserRole, album_id)
                self.albums.addItem(item)

        job.signals.result.connect(ready)
        self.track(job)

    def edit(self, operation: Callable) -> None:
        """Serialize a catalog edit and refresh dependent review views after completion."""
        photo_id = self.photo_id
        job = Job(lambda cancel, progress: operation())
        job.signals.result.connect(lambda _: self.refresh() if photo_id == self.photo_id else None)
        self.track(job)

    def add(self) -> None:
        """Add the requested entry without changing existing protected catalog decisions."""
        if self.photo_id is None:
            return
        name, accepted = QInputDialog.getText(self, "Add manual tag", "Tag:")
        if accepted and name.strip():
            photo_id = self.photo_id
            self.edit(lambda: self.service.add(photo_id, name))

    def review(self, accepted: bool) -> None:
        """Persist an explicit accepted or rejected tag decision."""
        item = self.tags.currentItem()
        if item is not None and self.photo_id is not None:
            photo_id, tag_id = self.photo_id, item.data(Qt.ItemDataRole.UserRole)
            self.edit(lambda: self.service.review(photo_id, tag_id, accepted))

    def add_album(self) -> None:
        """Add the selected photo to an existing or newly created virtual album."""
        if self.photo_id is None:
            return
        name, accepted = QInputDialog.getText(self, "Add to album", "Existing or new album name:")
        if accepted and name.strip():
            photo_id = self.photo_id
            self.edit(lambda: self.service.add_album(photo_id, name))

    def remove_album(self) -> None:
        """Remove album membership while retaining the photo and its other organization."""
        item = self.albums.currentItem()
        if item is not None and self.photo_id is not None:
            photo_id, album_id = self.photo_id, item.data(Qt.ItemDataRole.UserRole)
            self.edit(lambda: self.service.remove_album(photo_id, album_id))
