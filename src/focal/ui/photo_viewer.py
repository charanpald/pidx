"""Display original photos without modifying files."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import QEvent, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from focal.core.images import decode_image
from focal.core.jobs import Job
from focal.database.store import Photo, Store
from focal.ui.icons import ui_icon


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


class PhotoViewer(QtWidgets.QWidget):
    """Display and navigate originals in the current filtered library."""

    backRequested = Signal()
    drained = Signal()

    def __init__(
        self,
        photos: list[Photo],
        position: int,
        store: Store,
        pool: QThreadPool,
        parent: QtWidgets.QWidget | None = None,
        browse: dict | None = None,
        *,
        embedded: bool = False,
    ) -> None:
        """Bind filtered navigation and view controls to background original-image decoding."""
        super().__init__(parent, Qt.WindowType.Widget if embedded else Qt.WindowType.Window)
        self.embedded = embedded
        self.favorite_changes: dict[int, bool] = {}
        self.photos, self.position, self.store, self.pool = photos, position, store, pool
        self.browse = browse
        self.current: Photo | None = None
        self.total = len(photos)
        self.busy = False
        self.jobs: set[Job] = set()
        self.decode_jobs: set[Job] = set()
        self.generation = 0
        self.setWindowTitle("pidx · Photo viewer")
        self.resize(1100, 760)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        toolbar = QHBoxLayout()
        if embedded:
            self.back_button = QPushButton(ui_icon("back", self.palette()), "Back")
            self.back_button.setToolTip("Return to thumbnails (Escape)")
            self.back_button.clicked.connect(self.backRequested)
            toolbar.addWidget(self.back_button)
        self.scene = QGraphicsScene(self)
        self.canvas = Canvas(self.scene)
        self.canvas.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.canvas.setBackgroundBrush(QtGui.QColor("#141615"))
        self.canvas.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.canvas.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.canvas.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.canvas.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        actions = [
            ("Previous", "back", lambda: self.navigate(-1)),
            ("Next", "next", lambda: self.navigate(1)),
            ("Fit", "fit", self.fit),
            ("1:1", "actual", self.actual_size),
            ("Rotate view", "rotate", self.rotate),
        ]
        for title, glyph, callback in actions:
            if glyph == "fit":
                toolbar.addStretch(1)
            button = QPushButton(ui_icon(glyph, self.palette()), title)
            button.clicked.connect(callback)
            toolbar.addWidget(button)
        self.fullscreen_button = QPushButton(ui_icon("fullscreen", self.palette()), "Full screen")
        self.fullscreen_button.setToolTip("Toggle full screen (F11)")
        self.fullscreen_button.clicked.connect(self.toggle_fullscreen)
        toolbar.addWidget(self.fullscreen_button)
        self.favorite_button = QPushButton(ui_icon("star", self.palette()), "Favorite")
        self.favorite_button.setEnabled(False)
        self.favorite_button.clicked.connect(self.favorite)
        toolbar.addStretch(1)
        toolbar.addWidget(self.favorite_button)
        layout.addLayout(toolbar)
        layout.addWidget(self.canvas, 1)
        QShortcut(QKeySequence("Right"), self, lambda: self.navigate(1))
        QShortcut(QKeySequence("Left"), self, lambda: self.navigate(-1))
        QShortcut(QKeySequence("F11"), self, self.toggle_fullscreen)
        self.load()

    def toggle_fullscreen(self) -> None:
        """Toggle full screen while preserving the viewer's other window state flags."""
        window = self.window()
        window.setWindowState(window.windowState() ^ Qt.WindowState.WindowFullScreen)
        self.update_fullscreen_button()

    def update_fullscreen_button(self) -> None:
        """Reflect the fullscreen state of the window displaying this viewer."""
        self.fullscreen_button.setText(
            "Exit full screen" if self.window().isFullScreen() else "Full screen"
        )

    def changeEvent(self, event: QEvent) -> None:
        """Update fullscreen feedback for standalone viewer windows."""
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange:
            self.update_fullscreen_button()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        """Exit fullscreen on Escape, then return to the gallery on the next Escape."""
        if event.key() == Qt.Key.Key_Escape:
            if self.window().isFullScreen():
                self.toggle_fullscreen()
            elif self.embedded:
                self.backRequested.emit()
            else:
                self.close()
            event.accept()
            return
        super().keyPressEvent(event)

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
        self.canvas.resetTransform()
        self.scene.clear()
        self.current = None
        self.favorite_button.setEnabled(False)
        position = self.position
        browse = self.browse

        def decode(
            cancel: threading.Event, progress: Callable[[str], None]
        ) -> tuple[Photo, QImage, int, int] | None:
            """Resolve the filtered position and decode the selected original in a worker."""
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
            return photo, decode_image(Path(photo.path)), total, actual_position

        job = Job(decode)

        def ready(result: tuple[Photo, QImage, int, int] | None) -> None:
            """Apply a completed worker result only to the current view generation."""
            if generation == self.generation and result is not None:
                photo, image, self.total, self.position = result
                self.current = photo
                self.scene.addPixmap(QPixmap.fromImage(image))
                self.scene.setSceneRect(0, 0, image.width(), image.height())
                self.show_favorite(photo.favorite)
                self.favorite_button.setEnabled(not self.busy)
                self.fit()

        job.signals.result.connect(ready)

        def failed(message: str) -> None:
            """Display the worker failure while retaining existing catalog data."""
            if generation == self.generation:
                error = self.scene.addText("Unable to open image: " + message)
                error.setDefaultTextColor(self.canvas.palette().text().color())
                self.scene.setSceneRect(error.boundingRect())
                self.canvas.centerOn(error)

        job.signals.error.connect(failed)

        def finished() -> None:
            """Release completed worker state and update the available controls."""
            self.jobs.discard(job)
            self.decode_jobs.discard(job)
            if not self.jobs:
                self.drained.emit()

        job.signals.finished.connect(finished)
        self.jobs.add(job)
        self.decode_jobs.add(job)
        self.pool.start(job, 20)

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
            self.favorite_changes[photo.id] = value
            photo.favorite = value
            if self.current is photo:
                self.show_favorite(value)

        def finished() -> None:
            """Release completed worker state and update the available controls."""
            self.busy = False
            self.favorite_button.setEnabled(self.current is not None)
            self.jobs.discard(job)
            if not self.jobs:
                self.drained.emit()

        job.signals.result.connect(ready)
        job.signals.error.connect(
            lambda error: QMessageBox.warning(self, "Favorite could not be saved", error)
        )
        job.signals.finished.connect(finished)
        self.jobs.add(job)
        self.pool.start(job, 20)

    def cancel_decode(self) -> None:
        """Invalidate and cancel image reads while allowing catalog edits to finish."""
        for job in self.decode_jobs:
            job.cancel.set()
        self.generation += 1

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Defer closing until referenced background jobs have finished safely."""
        self.cancel_decode()
        if self.jobs:
            event.ignore()
            QTimer.singleShot(50, self.close)
            return
        self.scene.clear()
        super().closeEvent(event)
