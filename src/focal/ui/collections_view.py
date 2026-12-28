"""Browse and organize albums, duplicate candidates, and Trash."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import CancelledError

from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import QRectF, Qt, QThreadPool, Signal
from PySide6.QtGui import QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from focal.core.job_journal import JobJournal
from focal.core.jobs import Job
from focal.core.search import SearchFilters
from focal.core.settings import load_app_config
from focal.core.thumbnails import load_thumbnail
from focal.database.store import Photo, Store
from focal.services.duplicates import DuplicateService
from focal.services.library import Collection, LibraryService
from focal.ui.photo_grid import PhotoGrid, PhotoModel


class ComparisonPreview(QWidget):
    """Fit a duplicate-review preview into its available drawing area."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Reserve preview space before background image loading completes."""
        super().__init__(parent)
        self.pixmap = QPixmap()
        self.setMinimumSize(220, 220)

    def set_image(self, image: QImage) -> None:
        """Replace the comparison preview and request proportional repainting."""
        self.pixmap = QPixmap.fromImage(image)
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Draw the available preview proportionally within the widget bounds."""
        painter = QPainter(self)
        if self.pixmap.isNull():
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Preview unavailable")
            return
        size = self.pixmap.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        target = QRectF(
            (self.width() - size.width()) / 2,
            (self.height() - size.height()) / 2,
            size.width(),
            size.height(),
        )
        painter.drawPixmap(target, self.pixmap, QRectF(self.pixmap.rect()))


class ComparePhotos(QDialog):
    """Compare two fitted previews and source metadata without changing originals."""

    def __init__(
        self, photos: list[Photo], pool: QThreadPool, parent: QtWidgets.QWidget | None = None
    ) -> None:
        """Load two fitted previews while retaining worker references until safe dialog closure."""
        super().__init__(parent)
        self.setWindowTitle("Compare photos · Originals remain unchanged")
        self.resize(1000, 650)
        self.jobs: set[Job] = set()
        self.closing = False
        layout = QHBoxLayout(self)
        for photo in photos[:2]:
            column = QVBoxLayout()
            image = ComparisonPreview()
            column.addWidget(image, 1)
            details = QLabel(
                f"{photo.filename}\n{photo.width} × {photo.height} · {photo.size:,} bytes\n"
                f"Capture: {photo.capture}\n{photo.path}"
            )
            details.setWordWrap(True)
            column.addWidget(details)
            layout.addLayout(column, 1)

            def load_preview(
                cancel: threading.Event, progress: Callable[[str], None], item: Photo = photo
            ) -> QImage:
                """Decode the captured comparison candidate outside the GUI thread."""
                return load_thumbnail(item)

            job = Job(load_preview)
            job.signals.result.connect(image.set_image)

            def finished(item: Job = job) -> None:
                """Release completed worker state and update the available controls."""
                self.jobs.discard(item)
                if self.closing and not self.jobs:
                    self.reject()

            job.signals.finished.connect(finished)
            self.jobs.add(job)
            pool.start(job)

    def reject(self) -> None:
        """Cancel dialog work and wait until workers can release their references safely."""
        if self.jobs:
            self.closing = True
            for job in self.jobs:
                job.cancel.set()
            return
        super().reject()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Defer closing until referenced background jobs have finished safely."""
        if self.jobs:
            self.reject()
            event.ignore()
        else:
            super().closeEvent(event)


class CollectionsView(QWidget):
    """Browse paginated catalog groups and apply non-destructive batch edits."""

    changed = Signal()

    def __init__(
        self,
        mode: str,
        store: Store,
        pool: QThreadPool,
        viewer_pool: QThreadPool,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        """Bind one collection mode to paginated group queries and catalog-only edits."""
        super().__init__(parent)
        self.mode, self.store, self.pool, self.viewer_pool = mode, store, pool, viewer_pool
        self.library, self.duplicates = LibraryService(store), DuplicateService(store)
        self.journal = JobJournal(store)
        self.jobs: set[Job] = set()
        self.running: Job | None = None
        self.index_pool = QThreadPool(self)
        self.index_pool.setMaxThreadCount(1)
        self.offset = self.generation = 0
        self.cards: list[Collection] = []
        self.current: Collection | None = None
        self.closing = False
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        title = QLabel(mode)
        title.setProperty("role", "pageHeading")
        layout.addWidget(title)
        controls = QHBoxLayout()
        self.kind = QComboBox()
        self.kind.addItems(["Exact copies", "Visually similar"])
        self.kind.setVisible(mode == "Duplicates")
        self.kind.currentIndexChanged.connect(self.reset)
        controls.addWidget(self.kind)
        self.buttons: list[QPushButton] = []
        operations = []
        if mode == "Albums":
            operations = [
                ("New album", self.create_album),
                ("Rename", self.rename_album),
                ("Delete album", self.delete_album),
                ("Remove selected membership", self.remove_membership),
            ]
        if mode == "Trash":
            operations = [
                ("Restore selected photos", self.restore),
                ("Restore all photos…", self.restore_all),
                ("Empty Trash…", self.empty_trash),
            ]
        if mode == "Duplicates":
            operations = [("Find similar images", self.find_similar), ("Compare two", self.compare)]
        for text, callback in operations:
            button = QPushButton(text)
            button.clicked.connect(callback)
            controls.addWidget(button)
            self.buttons.append(button)
        if mode != "Trash":
            button = QPushButton("Move selected to catalog Trash")
            button.clicked.connect(self.trash)
            controls.addWidget(button)
            self.buttons.append(button)
        self.cancel_button = QPushButton("Cancel similarity scan")
        self.cancel_button.clicked.connect(self.cancel)
        self.cancel_button.setVisible(mode == "Duplicates")
        self.cancel_button.setEnabled(False)
        controls.addWidget(self.cancel_button)
        controls.addStretch()
        layout.addLayout(controls)
        self.status = QLabel(
            "Restore photos or empty Trash. Original files stay where they are."
            if mode == "Trash"
            else "Select a group to browse. Similarity is a review suggestion, not proof of duplication."
        )
        self.status.setWordWrap(True)
        self.status.setProperty("role", "mutedText")
        layout.addWidget(self.status)
        body = QHBoxLayout()
        body.setSpacing(14)
        self.left = QWidget()
        left = QVBoxLayout(self.left)
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self.select)
        left.addWidget(self.list, 1)
        paging = QHBoxLayout()
        self.previous = QPushButton("Previous")
        self.previous.clicked.connect(lambda: self.page(-1))
        self.next = QPushButton("Next")
        self.next.clicked.connect(lambda: self.page(1))
        paging.addWidget(self.previous)
        paging.addWidget(self.next)
        left.addLayout(paging)
        body.addWidget(self.left, 1)
        self.model = PhotoModel(store, pool)
        self.model.ranked_ids = ()
        self.model.failure.connect(self.error)
        self.grid = PhotoGrid(self.model)
        self.grid.setAccessibleName(f"{mode} photos")
        self.list.setAccessibleName(f"{mode} groups")
        self.kind.setAccessibleName("Duplicate matching method")
        body.addWidget(self.grid, 3)
        layout.addLayout(body, 1)
        self.left.setVisible(mode != "Trash")
        self.model.refresh()

    def track(self, job: Job, indexing: bool = False) -> None:
        """Retain worker references and connect completion, failure, and UI-state handlers."""
        self.jobs.add(job)
        job.signals.error.connect(self.error)

        def finished() -> None:
            """Release completed worker state and update the available controls."""
            self.jobs.discard(job)
            if self.running is job:
                self.running = None
                self.cancel_button.setEnabled(False)
            for button in self.buttons:
                button.setEnabled(not self.jobs and not self.closing)

        job.signals.finished.connect(finished)
        if indexing:
            self.running = job
            self.cancel_button.setEnabled(True)
            self.index_pool.start(job)
        else:
            self.pool.start(job)
        for button in self.buttons:
            button.setEnabled(False)

    def error(self, message: str) -> None:
        """Report an operation failure without modifying original photos."""
        if not self.closing:
            QMessageBox.warning(self, self.mode, message.strip().splitlines()[-1])

    def reset(self) -> None:
        """Return group pagination to the first page and reload current results."""
        self.offset = 0
        self.reload()

    def page(self, step: int) -> None:
        """Return one bounded page of records using the current query and ordering."""
        self.offset = max(0, self.offset + 100 * step)
        self.reload()

    def reload(self) -> None:
        """Load current records asynchronously and ignore obsolete view results."""
        self.generation += 1
        generation, offset, kind = self.generation, self.offset, self.kind.currentText()
        selected = self.current.key if self.current else None

        def read(cancel: threading.Event, progress: Callable[[str], None]) -> list[Collection]:
            """Load the requested records or image data outside the GUI thread."""
            if self.mode == "Albums":
                return self.library.albums(offset, 101)
            if self.mode == "Duplicates":
                return (
                    self.duplicates.exact(offset, 101)
                    if kind == "Exact copies"
                    else self.duplicates.similar(offset, 101)
                )
            return [
                Collection(
                    "trash",
                    "Catalog Trash",
                    self.store.count(filters=SearchFilters(in_trash=True)),
                    SearchFilters(in_trash=True),
                )
            ]

        job = Job(read)

        def ready(cards: list[Collection]) -> None:
            """Apply a completed worker result only to the current view generation."""
            if generation != self.generation or self.closing:
                return
            self.cards = cards[:100]
            self.list.clear()
            for card in self.cards:
                self.list.addItem(f"{card.title}\n{card.count:,} photos")
            self.next.setEnabled(len(cards) > 100)
            self.previous.setEnabled(offset > 0)
            row = next(
                (i for i, card in enumerate(self.cards) if card.key == selected),
                0 if self.cards else -1,
            )
            self.list.setCurrentRow(row)
            if not self.cards:
                self.current = None
                self.model.ranked_ids = ()
                self.model.refresh()
                self.status.setText(
                    "No groups on this page. Create an album or index similar images as appropriate."
                )

        job.signals.result.connect(ready)
        self.track(job)

    def select(self, row: int) -> None:
        """Browse the selected group using its authoritative metadata filters."""
        if 0 <= row < len(self.cards):
            self.current = self.cards[row]
            self.model.filters = self.current.filters
            self.model.ranked_ids = None
            self.model.refresh()
            self.status.setText(
                f"{self.current.title} · {self.current.count:,} catalog photos. Originals remain untouched."
            )

    def selected(self) -> tuple[list[int], dict[int, int], dict]:
        """Capture selected rows and known IDs before asynchronous batch resolution."""
        rows = [index.row() for index in self.grid.selectedIndexes()]
        return self.model.selection(rows)

    def edit(self, action: Callable) -> None:
        """Serialize a catalog edit and refresh dependent review views after completion."""
        job = Job(lambda cancel, progress: action())

        def ready(_: object) -> None:
            """Apply a completed worker result only to the current view generation."""
            self.reload()
            self.changed.emit()

        job.signals.result.connect(ready)
        self.track(job)

    def create_album(self) -> None:
        """Create or reuse a normalized virtual album without touching original files."""
        name, accepted = QInputDialog.getText(self, "New album", "Album name:")
        if accepted and name.strip():
            self.edit(lambda: self.library.create_album(name))

    def rename_album(self) -> None:
        """Rename an existing virtual album while rejecting normalized-name collisions."""
        if self.current:
            album_id = int(self.current.key)
            name, accepted = QInputDialog.getText(
                self, "Rename album", "Album name:", text=self.current.title
            )
            if accepted and name.strip():
                self.edit(lambda: self.library.rename_album(album_id, name))

    def delete_album(self) -> None:
        """Remove a virtual album and its memberships while retaining all photos."""
        if (
            self.current
            and QMessageBox.question(
                self,
                "Delete album",
                "Delete this album and its memberships? Original photos stay in place.",
            )
            == QMessageBox.StandardButton.Yes
        ):
            album_id = int(self.current.key)
            self.edit(lambda: self.library.delete_album(album_id))

    def remove_membership(self) -> None:
        """Remove selected photos from the current album without deleting originals."""
        snapshot = self.selected()
        if self.current and snapshot[0]:
            album_id = int(self.current.key)
            self.edit(
                lambda: self.library.assign_album(
                    self.model.resolve_selection(snapshot), album_id, False
                )
            )

    def trash(self) -> None:
        """Move selected records into recoverable catalog Trash without deleting files."""
        snapshot = self.selected()
        if (
            snapshot[0]
            and QMessageBox.question(
                self,
                "Catalog Trash",
                f"Move {len(snapshot[0])} selected photos to pidx Trash? Original files are not deleted.",
            )
            == QMessageBox.StandardButton.Yes
        ):
            self.edit(lambda: self.library.trash(self.model.resolve_selection(snapshot)))

    def restore(self) -> None:
        """Restore the selected catalog Trash entries."""
        snapshot = self.selected()
        if snapshot[0]:
            self.edit(lambda: self.library.trash(self.model.resolve_selection(snapshot), False))

    def restore_all(self) -> None:
        """Confirm a catalog-wide Trash restore and run it without blocking the GUI."""
        if self.jobs or self.closing or not self.model.total:
            return
        if (
            QMessageBox.question(
                self,
                "Restore all photos?",
                "Restore every photo in catalog Trash? Original files stay where they are.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            == QMessageBox.StandardButton.Yes
        ):
            self.edit(self.library.restore_all)

    def empty_trash(self) -> None:
        """Confirm permanent removal from the Trash view and commit it in a worker."""
        if self.jobs or self.closing or not self.model.total:
            return
        if (
            QMessageBox.question(
                self,
                "Empty Catalog Trash?",
                "Photos will disappear from Trash. Original files stay where they are. "
                "To bring them back later, use Add folder to re-import their originals.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            == QMessageBox.StandardButton.Yes
        ):
            self.edit(self.library.empty_trash)

    def find_similar(self) -> None:
        """Run a cancellable perceptual scan and retain the previous published generation on failure."""
        if self.running is not None or self.closing:
            return

        def execute(
            cancel: threading.Event, progress: Callable[[str], None]
        ) -> tuple[int, int] | None:
            """Perform the requested cancellable operation in a background worker."""
            config = load_app_config(self.store)
            try:
                return self.journal.execute(
                    "duplicates",
                    "library",
                    {},
                    cancel,
                    lambda report: self.duplicates.index(config.similar_distance, cancel, report),
                    progress,
                )
            except CancelledError:
                return None

        job = Job(execute)
        job.signals.progress.connect(self.status.setText)

        def ready(result: tuple[int, int] | None) -> None:
            """Apply a completed worker result only to the current view generation."""
            self.status.setText(
                "Similarity scan cancelled; previous results retained."
                if result is None
                else f"Similarity scan complete: {result[0]} indexed, {result[1]} errors. Review before organizing."
            )
            self.kind.setCurrentText("Visually similar")
            self.reload()

        job.signals.result.connect(ready)
        self.track(job, indexing=True)

    def compare(self) -> None:
        """Load two selected candidates and open fitted, non-destructive comparison previews."""
        snapshot = self.selected()

        def read(cancel: threading.Event, progress: Callable[[str], None]) -> list[Photo]:
            """Load the requested records or image data outside the GUI thread."""
            ids = self.model.resolve_selection(snapshot)[:2] if snapshot[0] else []
            return (
                self.store.page(limit=2, ranked_ids=tuple(ids))
                if ids
                else self.store.page(limit=2, **self.model.browse())
            )

        job = Job(read)

        def ready(photos: list[Photo]) -> None:
            """Apply a completed worker result only to the current view generation."""
            if len(photos) < 2:
                self.status.setText(
                    "Choose a group with two photos, or select two photos to compare."
                )
                return
            dialog = ComparePhotos(photos, self.viewer_pool, self)
            dialog.exec()
            dialog.deleteLater()

        job.signals.result.connect(ready)
        self.track(job)

    def cancel(self, resume: bool = False) -> None:
        """Request cancellation after the current non-interruptible operation."""
        if self.running:
            if not self.running.cancel.is_set():
                self.running.cancel.resume_on_restart = resume
            self.running.cancel.set()

    def shutdown(self) -> None:
        """Stop new work and preserve unfinished local indexing for restart."""
        self.closing = True
        self.cancel(resume=True)
