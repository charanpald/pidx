"""Display original photos without modifying files and edit catalog organization."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from pathlib import Path

from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import QSignalBlocker, Qt, QThreadPool, QTimer
from PySide6.QtGui import QColor, QImage, QKeySequence, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
)

from focal.ai.faces import FaceCard, FaceService
from focal.core.images import decode_image
from focal.core.jobs import Job
from focal.database.store import Photo, Store
from focal.services.library import LibraryService
from focal.services.tags import TagService
from focal.ui.icons import ui_icon
from focal.ui.tag_review import TagReview


class Canvas(QGraphicsView):
    """Provide fit, zoom, and pan behavior for the displayed photo."""

    fit_mode = True

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """Refit the displayed content when the widget changes size."""
        super().resizeEvent(event)
        if self.fit_mode and self.scene() is not None and not self.scene().sceneRect().isEmpty():
            self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        """Apply bounded pointer-centered zoom for mouse-wheel input."""
        self.fit_mode = False
        factor = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
        if 0.005 < self.transform().m11() * factor < 32:
            self.scale(factor, factor)


class PhotoViewer(QDialog):
    """Navigate filtered originals and save only catalog edits."""

    def __init__(
        self,
        photos: list[Photo],
        position: int,
        store: Store,
        pool: QThreadPool,
        parent: QtWidgets.QWidget | None = None,
        browse: dict | None = None,
    ) -> None:
        """Bind filtered navigation and catalog edits to background original-image decoding."""
        super().__init__(parent)
        self.photos, self.position, self.store, self.pool = photos, position, store, pool
        self.browse = browse
        self.current: Photo | None = None
        self.total = len(photos)
        self.busy = False
        self.jobs: set[Job] = set()
        self.decode_jobs: set[Job] = set()
        self.overlays: list = []
        self.generation = 0
        self.angle = 0
        self.setWindowTitle("pidx · Photo viewer")
        self.resize(1100, 760)
        layout = QHBoxLayout(self)
        left = QVBoxLayout()
        toolbar = QHBoxLayout()
        self.scene = QGraphicsScene(self)
        self.canvas = Canvas(self.scene)
        self.canvas.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.canvas.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        actions = [
            ("Previous", "back", lambda: self.navigate(-1)),
            ("Next", "next", lambda: self.navigate(1)),
            ("Fit", "fit", self.fit),
            ("1:1", "actual", self.actual_size),
            ("Rotate view", "rotate", self.rotate),
        ]
        for title, glyph, callback in actions:
            button = QPushButton(ui_icon(glyph, self.palette()), title)
            button.clicked.connect(callback)
            toolbar.addWidget(button)
        self.favorite_button = QPushButton(ui_icon("star", self.palette()), "Favorite")
        self.favorite_button.setEnabled(False)
        self.favorite_button.clicked.connect(self.favorite)
        toolbar.addWidget(self.favorite_button)
        self.rating = QSpinBox()
        self.rating.setRange(0, 5)
        self.rating.setPrefix("Rating: ")
        self.rating.setSpecialValueText("Unrated")
        self.rating.setEnabled(False)
        self.rating.valueChanged.connect(self.set_rating)
        toolbar.addWidget(self.rating)
        self.show_faces = QCheckBox("Face boxes")
        self.show_faces.toggled.connect(self.toggle_faces)
        toolbar.addWidget(self.show_faces)
        left.addLayout(toolbar)
        self.label = QLabel()
        left.addWidget(self.label)
        left.addWidget(self.canvas)
        layout.addLayout(left, 1)
        self.metadata = QTextEdit()
        self.metadata.setReadOnly(True)
        self.metadata.setMaximumWidth(300)
        self.tabs = QTabWidget()
        self.tabs.setMaximumWidth(380)
        self.tabs.addTab(self.metadata, "Metadata")
        self.tag_review = TagReview(TagService(store), pool, self)
        self.tabs.addTab(self.tag_review, "Tags & albums")
        layout.addWidget(self.tabs)
        QShortcut(QKeySequence("Right"), self, lambda: self.navigate(1))
        QShortcut(QKeySequence("Left"), self, lambda: self.navigate(-1))
        self.load()

    def show_favorite(self, favorite: bool) -> None:
        """Show the current catalog favorite state with a filled star and accessible label."""
        self.favorite_button.setIcon(ui_icon("star", self.palette(), filled=favorite))
        self.favorite_button.setAccessibleName("Remove favorite" if favorite else "Add favorite")

    def load(self) -> None:
        """Decode the current filtered photo asynchronously and ignore obsolete results."""
        for old_job in self.decode_jobs:
            old_job.cancel.set()
        self.generation += 1
        generation = self.generation
        self.angle = 0
        self.canvas.resetTransform()
        self.overlays.clear()
        self.scene.clear()
        self.current = None
        self.tag_review.set_photo(None)
        self.favorite_button.setEnabled(False)
        self.rating.setEnabled(False)
        self.label.setText("Loading photo…")
        self.metadata.clear()
        position = self.position
        browse = self.browse

        def decode(
            cancel: threading.Event, progress: Callable[[str], None]
        ) -> tuple[Photo, QImage, int, int, list[FaceCard]] | None:
            """Read the selected original and its current face overlays in a worker."""
            if browse is None:
                total = len(self.photos)
                photo = self.photos[position % total]
                actual_position = position % total
            else:
                total = self.store.count(
                    query=browse.get("query", ""),
                    favorites=browse.get("favorites", False),
                    person_id=browse.get("person_id"),
                    filters=browse.get("filters"),
                    ranked_ids=browse.get("ranked_ids"),
                )
                if total == 0:
                    raise OSError("No photos match this view anymore")
                actual_position = position % total
                records = self.store.page(actual_position, 1, **browse)
                if not records:
                    raise OSError("Library changed; reopen the photo")
                photo = records[0]
            if cancel.is_set():
                return None
            faces = FaceService(self.store).faces(photo_id=photo.id, limit=1000)
            return photo, decode_image(Path(photo.path)), total, actual_position, faces

        job = Job(decode)

        def ready(result: tuple[Photo, QImage, int, int, list[FaceCard]] | None) -> None:
            """Apply a completed worker result only to the current view generation."""
            if generation == self.generation and result is not None:
                photo, image, self.total, self.position, faces = result
                self.current = photo
                self.tag_review.set_photo(photo.id)
                self.scene.addPixmap(QPixmap.fromImage(image))
                self.scene.setSceneRect(0, 0, image.width(), image.height())
                for face in faces:
                    x1, y1, x2, y2 = face.box
                    pen = QPen(QColor("#63d7a1" if face.locked else "#f6bd60"))
                    pen.setCosmetic(True)
                    pen.setWidth(2)
                    box = self.scene.addRect(
                        x1 * image.width(),
                        y1 * image.height(),
                        (x2 - x1) * image.width(),
                        (y2 - y1) * image.height(),
                        pen,
                    )
                    box.setToolTip(face.name + (" (confirmed)" if face.locked else " (suggested)"))
                    box.setVisible(self.show_faces.isChecked())
                    self.overlays.append(box)
                self.label.setText(f"{photo.filename} · {self.position + 1} of {self.total}")
                self.metadata.setPlainText(
                    f"{photo.path}\n{photo.width} × {photo.height} · {photo.size:,} bytes\n"
                    + "\n".join(f"{k}: {v}" for k, v in json.loads(photo.metadata_json).items())
                )
                if faces:
                    self.metadata.append(
                        "\nPeople (review matches):\n"
                        + "\n".join(
                            face.name + (" · confirmed" if face.locked else " · suggested")
                            for face in faces
                        )
                    )
                self.show_favorite(photo.favorite)
                self.favorite_button.setEnabled(True)
                with QSignalBlocker(self.rating):
                    self.rating.setValue(photo.rating)
                self.rating.setEnabled(True)
                self.fit()

        job.signals.result.connect(ready)

        def failed(message: str) -> None:
            """Display the worker failure while retaining existing catalog data."""
            if generation == self.generation:
                self.label.setText("Unable to open image: " + message)

        job.signals.error.connect(failed)

        def finished() -> None:
            """Release completed worker state and update the available controls."""
            self.jobs.discard(job)
            self.decode_jobs.discard(job)

        job.signals.finished.connect(finished)
        self.jobs.add(job)
        self.decode_jobs.add(job)
        self.pool.start(job, 20)

    def set_rating(self, value: int) -> None:
        """Persist the selected catalog rating without rewriting EXIF."""
        if self.current is None:
            return
        photo_id = self.current.id
        self.rating.setEnabled(False)
        job = Job(lambda cancel, progress: LibraryService(self.store).rating([photo_id], value))
        self.jobs.add(job)
        job.signals.error.connect(lambda message: QMessageBox.warning(self, "Rating", message))

        def finished() -> None:
            """Release completed worker state and update the available controls."""
            self.jobs.discard(job)
            if self.current is not None and self.current.id == photo_id:
                self.rating.setEnabled(True)

        job.signals.finished.connect(finished)
        self.pool.start(job)

    def toggle_faces(self, visible: bool) -> None:
        """Show or hide current identity overlays on the displayed photo."""
        for item in self.overlays:
            item.setVisible(visible)

    def fit(self) -> None:
        """Fit the complete displayed image into the available viewer canvas."""
        self.canvas.fit_mode = True
        self.canvas.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def actual_size(self) -> None:
        """Display one image pixel per canvas pixel and disable automatic fitting."""
        self.canvas.fit_mode = False
        self.canvas.resetTransform()

    def rotate(self) -> None:
        """Rotate only the displayed view without rewriting the original image."""
        self.canvas.rotate(90)
        if self.canvas.fit_mode:
            self.fit()

    def navigate(self, step: int) -> None:
        """Move through the full filtered catalog, including uncached metadata pages."""
        self.position += step
        self.load()

    def favorite(self) -> None:
        """Toggle the catalog favorite state without changing original metadata."""
        photo = self.current
        if photo is None or self.busy:
            return
        self.busy = True
        self.favorite_button.setEnabled(False)
        job = Job(lambda cancel, progress: self.store.favorite(photo.id))

        def ready(value: bool) -> None:
            """Apply a completed worker result only to the current view generation."""
            photo.favorite = value
            if self.current is photo:
                self.show_favorite(value)

        def finished() -> None:
            """Release completed worker state and update the available controls."""
            self.busy = False
            self.favorite_button.setEnabled(self.current is not None)
            self.jobs.discard(job)

        job.signals.result.connect(ready)
        job.signals.error.connect(
            lambda error: QMessageBox.warning(self, "Favorite could not be saved", error)
        )
        job.signals.finished.connect(finished)
        self.jobs.add(job)
        self.pool.start(job, 20)

    def reject(self) -> None:
        """Cancel dialog work and wait until workers can release their references safely."""
        if self.jobs or self.tag_review.jobs:
            for job in self.decode_jobs:
                job.cancel.set()
            self.generation += 1
            QTimer.singleShot(50, self.reject)
            return
        super().reject()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Defer closing until referenced background jobs have finished safely."""
        for job in self.decode_jobs:
            job.cancel.set()
        self.generation += 1
        if self.jobs or self.tag_review.jobs:
            event.ignore()
            QTimer.singleShot(50, self.close)
            return
        self.overlays.clear()
        self.scene.clear()
        super().closeEvent(event)
