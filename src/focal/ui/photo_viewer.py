"""Display original photos without modifying files."""

from __future__ import annotations

import threading
from collections.abc import Callable
from html import escape
from pathlib import Path

from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import QEvent, QPoint, QRectF, QSettings, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from focal.ai.faces import FaceCard, FaceService
from focal.core.images import decode_image
from focal.core.jobs import Job
from focal.database.store import Photo, Store
from focal.ui.desktop_files import open_in_editor, reveal_in_file_manager
from focal.ui.icons import ui_icon
from focal.ui.person_name import PersonNameConflict
from focal.ui.photo_properties import PhotoProperties
from focal.ui.video_player import VideoPlayer


class Canvas(QGraphicsView):
    """Provide fit, zoom, and pan behavior for the displayed photo."""

    fit_mode = True
    hovered_face: FaceRegion | None = None

    def face_at(self, point: QPoint) -> FaceRegion | None:
        """Find the face hit region at a position in the viewport."""
        item = self.itemAt(point)
        return item if isinstance(item, FaceRegion) else None

    def highlight_face(self, face: FaceRegion | None) -> None:
        """Highlight only the face under the pointer and use an arrow when idle."""
        if self.hovered_face is not face:
            if self.hovered_face is not None:
                self.hovered_face.set_highlighted(False)
            if face is not None:
                face.set_highlighted(True)
            self.hovered_face = face
        self.viewport().setCursor(
            Qt.CursorShape.PointingHandCursor if face is not None else Qt.CursorShape.ArrowCursor
        )

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        """Hit-test pointer movement directly and leave pressed-button movement to panning."""
        super().mouseMoveEvent(event)
        if event.buttons() == Qt.MouseButton.NoButton:
            self.highlight_face(self.face_at(event.position().toPoint()))

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        """Restore hover feedback after releasing a drag."""
        super().mouseReleaseEvent(event)
        if event.buttons() == Qt.MouseButton.NoButton:
            self.highlight_face(self.face_at(event.position().toPoint()))

    def viewportEvent(self, event: QEvent) -> bool:
        """Clear the face outline when the pointer leaves the photo viewport."""
        if event.type() == QEvent.Type.Leave:
            self.highlight_face(None)
        return super().viewportEvent(event)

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


class FaceRegion(QGraphicsRectItem):
    """Highlight a hovered face in image coordinates while allowing drag-to-pan."""

    def __init__(self, rect: QRectF, face: FaceCard) -> None:
        """Bind the transparent hit region to a catalog face."""
        super().__init__(rect)
        self.face = face
        self.setPen(QtGui.QPen(Qt.PenStyle.NoPen))
        self.setBrush(QtGui.QBrush(QtGui.QColor(0, 0, 0, 0)))
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setToolTip(f"<p>{escape(face.name)}<br>Right-click to change the name</p>")
        self.setZValue(1)

    def set_highlighted(self, highlighted: bool) -> None:
        """Toggle the outline, keeping its stroke width constant across zoom levels."""
        outline = QtGui.QPen(Qt.PenStyle.NoPen)
        if highlighted:
            outline = QtGui.QPen(QtGui.QColor("#ffd166"), 2)
            outline.setCosmetic(True)
        self.setPen(outline)


class PhotoViewer(QtWidgets.QWidget):
    """Display and navigate originals in the current filtered library."""

    backRequested = Signal()
    drained = Signal()
    personNameRequested = Signal(int, str)
    transcriptRequested = Signal(int)
    captionRequested = Signal(int)
    ocrRequested = Signal(int)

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
        face_service: FaceService | None = None,
        transcripts_enabled: bool = False,
        captions_enabled: bool = False,
        ocr_enabled: bool = False,
        start_video_ms: int | None = None,
        settings: QSettings | None = None,
    ) -> None:
        """Bind filtered navigation and view controls to background original-image decoding."""
        super().__init__(parent, Qt.WindowType.Widget if embedded else Qt.WindowType.Window)
        self.embedded = embedded
        self.transcripts_enabled = transcripts_enabled
        self.captions_enabled = captions_enabled
        self.ocr_enabled = ocr_enabled
        self.start_video_ms = start_video_ms
        self.settings = settings
        self.face_service = face_service
        self.face_job: Job | None = None
        self.face_regions: list[FaceRegion] = []
        self.person_editing_available = False
        self.person_being_named: tuple[int, str] | None = None
        self.favorite_changes: dict[int, bool] = {}
        self.toolbar_icons: dict[QPushButton, str] = {}
        self.image_buttons: list[QPushButton] = []
        self.video_controls = False
        self.video: VideoPlayer | None = None
        self.photos, self.position, self.store, self.pool = photos, position, store, pool
        self.browse = browse
        self.current: Photo | None = None
        self.total = len(photos)
        self.busy = False
        self.jobs: set[Job] = set()
        self.decode_jobs: set[Job] = set()
        self.generation = 0
        self.setWindowTitle("pidx · Viewer")
        self.resize(1100, 760)
        self.setContentsMargins(0, 0, 0, 0)
        layout = QVBoxLayout(self)
        self.viewer_layout = layout
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.toolbar_bar = QtWidgets.QWidget()
        self.toolbar_bar.setObjectName("viewerToolbar")
        toolbar = QHBoxLayout(self.toolbar_bar)
        toolbar.setContentsMargins(10, 8, 10, 8)
        toolbar.setSpacing(6)
        if embedded:
            self.back_button = QPushButton(ui_icon("back", self.palette()), "Back")
            self.toolbar_icons[self.back_button] = "back"
            self.back_button.setAccessibleName("Back")
            self.back_button.setToolTip("Return to thumbnails (Escape)")
            self.back_button.clicked.connect(self.backRequested)
            toolbar.addWidget(self.back_button)
        self.scene = QGraphicsScene(self)
        self.canvas = Canvas(self.scene)
        self.canvas.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.canvas.setBackgroundBrush(QtGui.QColor("#0f1210"))
        self.canvas.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.canvas.customContextMenuRequested.connect(self.photo_menu)
        if self.face_service is not None:
            self.canvas.viewport().setMouseTracking(True)
        self.canvas.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.canvas.highlight_face(None)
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
            self.toolbar_icons[button] = glyph
            button.setAccessibleName(title)
            button.setToolTip(title)
            button.clicked.connect(callback)
            if glyph in ("fit", "actual", "rotate"):
                self.image_buttons.append(button)
            toolbar.addWidget(button)
        self.fullscreen_button = QPushButton(ui_icon("fullscreen", self.palette()), "Full screen")
        self.toolbar_icons[self.fullscreen_button] = "fullscreen"
        self.fullscreen_button.setAccessibleName("Full screen")
        self.fullscreen_button.setToolTip("Full screen (F11)")
        self.fullscreen_button.clicked.connect(self.toggle_fullscreen)
        toolbar.addWidget(self.fullscreen_button)
        self.favorite_button = QPushButton(ui_icon("star", self.palette()), "Favorite")
        self.toolbar_icons[self.favorite_button] = "star"
        self.favorite_button.setAccessibleName("Add favorite")
        self.favorite_button.setToolTip("Add favorite")
        self.favorite_button.setEnabled(False)
        self.favorite_button.clicked.connect(self.favorite)
        toolbar.addStretch(1)
        toolbar.addWidget(self.favorite_button)
        layout.addWidget(self.toolbar_bar)
        self.person_name_row = QtWidgets.QWidget()
        name_layout = QHBoxLayout(self.person_name_row)
        name_label = QLabel("Person name")
        self.person_name = QLineEdit()
        self.person_name.setAccessibleName("Person name")
        self.person_name.setMaxLength(200)
        name_label.setBuddy(self.person_name)
        self.save_person_name_button = QPushButton("Save name")
        self.save_person_name_button.clicked.connect(self.save_person_name)
        self.person_name.returnPressed.connect(self.save_person_name)
        cancel_name = QPushButton("Cancel")
        cancel_name.clicked.connect(self.cancel_person_name)
        name_layout.addWidget(name_label)
        name_layout.addWidget(self.person_name, 1)
        name_layout.addWidget(self.save_person_name_button)
        name_layout.addWidget(cancel_name)
        self.person_name_row.hide()
        layout.addWidget(self.person_name_row)
        self.name_conflict = PersonNameConflict()
        layout.addWidget(self.name_conflict)
        layout.addWidget(self.canvas, 1)
        self.face_status: QLabel | None = None
        if self.face_service is not None:
            self.face_status = QLabel("No face labels for this photo")
            self.face_status.setObjectName("viewerFaceStatus")
            self.face_status.setContentsMargins(14, 6, 14, 8)
            self.face_status.hide()
            layout.addWidget(self.face_status)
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
        fullscreen = self.window().isFullScreen()
        action = "Exit full screen" if fullscreen else "Full screen"
        glyph = "fit" if fullscreen else "fullscreen"
        self.toolbar_icons[self.fullscreen_button] = glyph
        self.fullscreen_button.setIcon(ui_icon(glyph, self.palette()))
        self.fullscreen_button.setAccessibleName(action)
        self.fullscreen_button.setToolTip(f"{action} (F11)")
        self.fullscreen_button.setText("" if self.video_controls else action)

    def changeEvent(self, event: QEvent) -> None:
        """Keep fullscreen feedback and painted toolbar icons in sync with the window."""
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange:
            self.update_fullscreen_button()
        elif event.type() == QEvent.Type.PaletteChange:
            for button, glyph in self.toolbar_icons.items():
                active = button.property("active") is True
                button.setIcon(ui_icon(glyph, self.palette(), accent=active, filled=active))

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        """Use Escape to dismiss a rename, exit fullscreen, or return to the gallery."""
        if event.key() == Qt.Key.Key_Escape:
            if self.person_being_named is not None or self.name_conflict.source_id is not None:
                self.cancel_person_name()
            elif self.window().isFullScreen():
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
        self.favorite_button.setIcon(
            ui_icon("star", self.palette(), accent=favorite, filled=favorite)
        )
        self.favorite_button.setProperty("active", favorite)
        self.favorite_button.style().unpolish(self.favorite_button)
        self.favorite_button.style().polish(self.favorite_button)
        action = "Remove favorite" if favorite else "Add favorite"
        self.favorite_button.setAccessibleName(action)
        self.favorite_button.setToolTip(action)

    def load(self) -> None:
        """Decode the current filtered photo asynchronously and ignore obsolete results."""
        self.cancel_person_name()
        if self.video is not None and self.video.isVisibleTo(self):
            self.video.clear()
            self.video.hide()
            self.canvas.show()
        self.set_video_controls(False)
        for old_job in self.decode_jobs:
            old_job.cancel.set()
        self.generation += 1
        generation = self.generation
        self.canvas.resetTransform()
        self.canvas.highlight_face(None)
        if self.face_status is not None:
            self.face_status.hide()
        self.face_regions.clear()
        self.scene.clear()
        self.current = None
        self.favorite_button.setEnabled(False)
        position = self.position
        browse = self.browse

        def decode(
            cancel: threading.Event, progress: Callable[[str], None]
        ) -> tuple[Photo, QImage | None, int, int] | None:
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
            image = None if photo.is_video else decode_image(Path(photo.path))
            return photo, image, total, actual_position

        job = Job(decode)

        def ready(result: tuple[Photo, QImage | None, int, int] | None) -> None:
            """Apply a completed worker result only to the current view generation."""
            if generation == self.generation and result is not None:
                photo, image, self.total, self.position = result
                self.current = photo
                self.show_favorite(photo.favorite)
                self.favorite_button.setEnabled(not self.busy)
                if image is None:
                    self.open_video(photo)
                else:
                    self.scene.addPixmap(QPixmap.fromImage(image))
                    self.scene.setSceneRect(0, 0, image.width(), image.height())
                    self.fit()
                    self.refresh_faces()

        job.signals.result.connect(ready)

        def failed(message: str) -> None:
            """Display the worker failure while retaining existing catalog data."""
            if generation == self.generation:
                error = self.scene.addText("Unable to open image: " + message)
                error.setDefaultTextColor(self.canvas.palette().text().color())
                self.scene.setSceneRect(error.boundingRect())
                self.canvas.centerOn(error)

        job.signals.error.connect(failed)
        self.submit_read(job)

    def open_video(self, photo: Photo) -> None:
        """Swap the image canvas for the inline player without changing viewer navigation."""
        if self.video is None:
            self.video = VideoPlayer(self, self.settings)
            self.video.output.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            self.video.output.customContextMenuRequested.connect(self.video_menu)
            self.viewer_layout.insertWidget(
                self.viewer_layout.indexOf(self.canvas) + 1, self.video, 1
            )
        self.canvas.hide()
        self.set_video_controls(True)
        self.video.show()
        self.video.open_video(Path(photo.path), self.start_video_ms)
        self.start_video_ms = None
        self.video.play_button.setFocus()

    def set_video_controls(self, active: bool) -> None:
        """Use icon-only shared controls for videos and restore photo controls on return."""
        if self.video_controls == active:
            return
        self.video_controls = active
        for button in self.image_buttons:
            button.setVisible(not active)
        if self.embedded:
            glyph = "photos" if active else "back"
            self.toolbar_icons[self.back_button] = glyph
            self.back_button.setIcon(ui_icon(glyph, self.palette()))
        for button in self.toolbar_icons:
            label = "Favorite" if button is self.favorite_button else button.accessibleName()
            button.setText("" if active else label)

    def video_menu(self, point: QPoint) -> None:
        """Show the catalog context menu at the pointer on the video output."""
        if self.video is not None:
            self.show_item_menu(self.video.output.mapToGlobal(point))

    def submit_read(self, job: Job) -> None:
        """Track cancellable viewer reads until their signals have drained."""

        def finished() -> None:
            """Release completed worker state and update the available controls."""
            self.jobs.discard(job)
            self.decode_jobs.discard(job)
            if self.face_job is job:
                self.face_job = None
            if not self.jobs:
                self.drained.emit()

        job.signals.finished.connect(finished)
        self.jobs.add(job)
        self.decode_jobs.add(job)
        self.pool.start(job, 20)

    def refresh_faces(self) -> None:
        """Load current supported face regions without decoding or moving the photo again."""
        service, photo, status = self.face_service, self.current, self.face_status
        if service is None or photo is None or photo.is_video or status is None:
            return
        if self.face_job is not None:
            self.face_job.cancel.set()
        generation = self.generation
        job = Job(lambda cancel, progress: service.faces(photo_id=photo.id, limit=None))

        def ready(faces: list[FaceCard]) -> None:
            """Replace hit regions only if this read still applies to the displayed photo."""
            if generation != self.generation or job.cancel.is_set():
                return
            self.canvas.highlight_face(None)
            for region in self.face_regions:
                self.scene.removeItem(region)
            self.face_regions.clear()
            width, height = self.scene.width(), self.scene.height()
            for face in faces:
                x1, y1, x2, y2 = face.box
                region = FaceRegion(
                    QRectF(x1 * width, y1 * height, (x2 - x1) * width, (y2 - y1) * height), face
                )
                self.scene.addItem(region)
                self.face_regions.append(region)
            status.setVisible(not faces)
            viewport = self.canvas.viewport()
            if viewport.underMouse():
                point = viewport.mapFromGlobal(QtGui.QCursor.pos())
                self.canvas.highlight_face(self.canvas.face_at(point))

        job.signals.result.connect(ready)
        self.face_job = job
        self.submit_read(job)

    def photo_menu(self, point: QPoint) -> None:
        """Offer actions for the loaded photo and rename a face group when hit."""
        self.show_item_menu(self.canvas.viewport().mapToGlobal(point), self.canvas.face_at(point))

    def set_person_editing_available(self, available: bool) -> None:
        """Gate name saves and merge decisions while the face worker is busy."""
        self.person_editing_available = available
        self.save_person_name_button.setEnabled(available)
        self.name_conflict.merge_button.setEnabled(available)

    def edit_person_name(self, person_id: int, name: str) -> None:
        """Open the viewer's inline name field for the group under the menu."""
        if self.person_editing_available:
            self.name_conflict.dismiss()
            self.person_being_named = (person_id, name)
            self.person_name.setText(name)
            self.person_name_row.show()
            self.person_name.setFocus()
            self.person_name.selectAll()

    def cancel_person_name(self) -> None:
        """Clear pending edits and merge choices for the displayed photo."""
        self.person_being_named = None
        self.person_name_row.hide()
        self.name_conflict.dismiss()

    def save_person_name(self) -> None:
        """Submit a changed name for the group captured when editing began."""
        if self.person_being_named is None or not self.person_editing_available:
            return
        person_id, previous_name = self.person_being_named
        name = self.person_name.text().strip()
        if name:
            self.cancel_person_name()
            if name != previous_name:
                self.personNameRequested.emit(person_id, name)

    def show_item_menu(self, global_position: QPoint, region: FaceRegion | None = None) -> None:
        """Expose the appropriate catalog and viewer actions at a global position."""
        photo = self.current
        if photo is None:
            return
        menu = QMenu(self)
        if region is not None and region.face.person_id is not None:
            person_id, name = region.face.person_id, region.face.name
            menu.addAction(
                "Change person name…", lambda: self.edit_person_name(person_id, name)
            ).setEnabled(self.person_editing_available)
            menu.addSeparator()
        favorite = menu.addAction(
            "Remove favorite" if photo.favorite else "Add favorite", self.favorite
        )
        favorite.setEnabled(not self.busy)
        menu.addAction(
            "Copy file path", lambda: QtWidgets.QApplication.clipboard().setText(photo.path)
        )
        menu.addAction("File properties…", lambda: PhotoProperties(photo, self).open())
        if self.transcripts_enabled and photo.is_video:
            menu.addAction("Transcript…", lambda: self.transcriptRequested.emit(photo.id))
        if not photo.is_video:
            if self.captions_enabled and not photo.trashed and not photo.missing:
                menu.addAction("Caption…", lambda: self.captionRequested.emit(photo.id))
            if self.ocr_enabled and not photo.trashed and not photo.missing:
                menu.addAction("Recognized text…", lambda: self.ocrRequested.emit(photo.id))
            menu.addAction(
                "Open in external editor…", lambda: open_in_editor(self, Path(photo.path))
            )
        menu.addAction(
            "Open in file manager", lambda: reveal_in_file_manager(self, Path(photo.path))
        )
        menu.addSeparator()
        if not photo.is_video:
            menu.addAction("Fit", self.fit)
            menu.addAction("1:1", self.actual_size)
            menu.addAction("Rotate view", self.rotate)
        menu.addAction(self.fullscreen_button.accessibleName(), self.toggle_fullscreen)
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(global_position)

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
        """Release playback and cancel image reads while allowing catalog edits to finish."""
        if self.video is not None:
            self.video.clear()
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
        self.canvas.highlight_face(None)
        self.scene.clear()
        super().closeEvent(event)
