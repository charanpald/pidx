"""Virtualize catalog pages and bound asynchronous thumbnail caches."""

from __future__ import annotations

from collections import OrderedDict

from PySide6 import QtCore, QtGui
from PySide6.QtCore import (
    QAbstractListModel,
    QModelIndex,
    QPersistentModelIndex,
    QSize,
    Qt,
    QThreadPool,
    Signal,
)
from PySide6.QtGui import QIcon, QPainter, QPalette, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QListView,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
)

from focal.core.jobs import Job
from focal.core.search import SearchFilters
from focal.core.thumbnails import load_thumbnail
from focal.database.store import Photo, Store

PAGE_SIZE = 200
MAX_PAGES = 8
MAX_ICONS = 256
VIDEO_ROLE = Qt.ItemDataRole.UserRole + 2
FAVORITE_ROLE = Qt.ItemDataRole.UserRole + 1


class PhotoModel(QAbstractListModel):
    """Virtual rows with bounded metadata pages and decoded thumbnail caches."""

    failure = Signal(str)
    totalChanged = Signal(int)

    def __init__(self, store: Store, pool: QThreadPool, photos: list[Photo] | None = None) -> None:
        """Initialize caches, optionally with one bounded page already read by a worker."""
        super().__init__()
        self.store, self.pool = store, pool
        self.pages: OrderedDict[int, list[Photo]] = OrderedDict()
        self.icons: OrderedDict[int, QIcon] = OrderedDict()
        self.loading: set[int] = set()
        self.pending: set[int] = set()
        self.jobs: set[Job] = set()
        self.query = ""
        self.favorites = False
        self.person_id: int | None = None
        self.filters: SearchFilters | None = None
        self.ranked_ids: tuple[int, ...] | None = None
        self.scores: dict[int, float] = {}
        self.sort_key = "capture"
        self.fetching = False
        self.generation = 0
        self.total = len(photos) if photos is not None else 0
        if photos is not None:
            self.pages[0] = photos

    @property
    def photos(self) -> list[Photo]:
        """Cached records only; use photo_at for a global row."""
        return [photo for page in sorted(self.pages) for photo in self.pages[page]]

    def browse(self) -> dict:
        """Capture the current immutable filter and ordering state for navigation."""
        return dict(
            query=self.query,
            favorites=self.favorites,
            sort=self.sort_key,
            person_id=self.person_id,
            filters=self.filters,
            ranked_ids=self.ranked_ids,
        )

    def selection(self, rows: list[int]) -> tuple[list[int], dict[int, int], dict]:
        """Snapshot selected rows, displayed photo IDs, and current browse constraints."""
        known = {}
        for row in rows:
            page, offset = divmod(row, PAGE_SIZE)
            if page in self.pages and offset < len(self.pages[page]):
                known[row] = self.pages[page][offset].id
        return list(rows), known, self.browse()

    def resolve_selection(self, snapshot: tuple[list[int], dict[int, int], dict]) -> list[int]:
        """Resolve uncached selection pages in a worker, retaining IDs already displayed."""
        rows, known, browse = snapshot
        wanted: dict[int, list[int]] = {}
        resolved = dict(known)
        for row in rows:
            if row not in known:
                wanted.setdefault(row // PAGE_SIZE, []).append(row)
        for page, selected_rows in sorted(wanted.items()):
            records = self.store.page(page * PAGE_SIZE, PAGE_SIZE, **browse)
            for row in selected_rows:
                offset = row % PAGE_SIZE
                if offset < len(records):
                    resolved[row] = records[offset].id
        return list(dict.fromkeys(resolved[row] for row in rows if row in resolved))

    def rowCount(
        self, parent: QtCore.QModelIndex | QtCore.QPersistentModelIndex | None = None
    ) -> int:
        """Return the full filtered row count independently of cached pages."""
        return 0 if parent is not None and parent.isValid() else self.total

    def photo_at(self, row: int) -> Photo | None:
        """Return a cached global row or request its metadata page asynchronously."""
        if not 0 <= row < self.total:
            return None
        page, offset = divmod(row, PAGE_SIZE)
        records = self.pages.get(page)
        if records is None:
            self.request_page(page)
            return None
        self.pages.move_to_end(page)
        return records[offset] if offset < len(records) else None

    def data(
        self,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> str | QIcon | bool | None:
        """Return display metadata or an asynchronously loaded icon for a virtual row."""
        if not index.isValid() or role == Qt.ItemDataRole.DisplayRole:
            return None
        photo = self.photo_at(index.row())
        if photo is None:
            return "Loading…" if role == Qt.ItemDataRole.AccessibleTextRole else None
        if role == Qt.ItemDataRole.AccessibleTextRole:
            label = f"{photo.filename}, video" if photo.is_video else photo.filename
            return f"{label}, favorite" if photo.favorite else label
        if role == VIDEO_ROLE:
            return photo.is_video
        if role == FAVORITE_ROLE:
            return photo.favorite
        if role == Qt.ItemDataRole.ToolTipRole:
            score = self.scores.get(photo.id)
            return (
                photo.path
                if score is None
                else f"{photo.path}\nRelevance estimate (cosine): {score:.3f}"
            )
        if role == Qt.ItemDataRole.DecorationRole:
            icon = self.icons.get(photo.id)
            if icon is not None:
                self.icons.move_to_end(photo.id)
                return icon
            if photo.id not in self.loading:
                self.load_thumbnail(photo, index.row())
            return QIcon()
        return None

    def track(self, job: Job, priority: int) -> None:
        """Retain worker references and connect completion, failure, and UI-state handlers."""
        self.jobs.add(job)
        job.signals.finished.connect(lambda: self.jobs.discard(job))
        self.pool.start(job, priority)

    def load_thumbnail(self, photo: Photo, row: int) -> None:
        """Read or regenerate a thumbnail in a worker before publishing its icon."""
        self.loading.add(photo.id)
        generation = self.generation
        job = Job(
            lambda cancel, progress: load_thumbnail(photo).scaled(
                256,
                256,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

        def ready(image: QtGui.QImage) -> None:
            """Apply a completed worker result only to the current view generation."""
            if generation != self.generation:
                return
            self.loading.discard(photo.id)
            if len(self.icons) >= MAX_ICONS:
                self.icons.popitem(last=False)
            self.icons[photo.id] = QIcon(QPixmap.fromImage(image))
            self.dataChanged.emit(self.index(row), self.index(row))

        job.signals.result.connect(ready)

        def failed(_: object) -> None:
            """Display the worker failure while retaining existing catalog data."""
            if generation == self.generation:
                self.loading.discard(photo.id)
                if len(self.icons) >= MAX_ICONS:
                    self.icons.popitem(last=False)
                self.icons[photo.id] = QIcon()
                self.dataChanged.emit(self.index(row), self.index(row))

        job.signals.error.connect(failed)
        self.track(job, 10)

    def request_page(self, page: int) -> None:
        """Load a missing metadata page without exceeding the bounded page cache."""
        if page in self.pending:
            return
        self.pending.add(page)
        generation = self.generation
        query, favorites, sort, person_id = (
            self.query,
            self.favorites,
            self.sort_key,
            self.person_id,
        )
        filters, ranked_ids = self.filters, self.ranked_ids
        job = Job(
            lambda cancel, progress: self.store.page(
                page * PAGE_SIZE, PAGE_SIZE, query, favorites, sort, person_id, filters, ranked_ids
            )
        )

        def ready(photos: list[Photo]) -> None:
            """Apply a completed worker result only to the current view generation."""
            if generation != self.generation:
                return
            self.pending.discard(page)
            if len(self.pages) >= MAX_PAGES:
                self.pages.popitem(last=False)
            self.pages[page] = photos
            first = page * PAGE_SIZE
            last = min(first + PAGE_SIZE, self.total) - 1
            if last >= first:
                self.dataChanged.emit(self.index(first), self.index(last))

        def failed(message: str) -> None:
            """Display the worker failure while retaining existing catalog data."""
            if generation == self.generation:
                self.pending.discard(page)
                self.pages[page] = []  # Do not repeatedly retry an error during every repaint.
                if len(self.pages) > MAX_PAGES:
                    self.pages.popitem(last=False)
                self.failure.emit(message)

        job.signals.result.connect(ready)
        job.signals.error.connect(failed)
        self.track(job, 5)

    def update_favorites(self, values: dict[int, bool]) -> None:
        """Update cached favorite badges without resetting selection, scroll, or thumbnails."""
        if self.favorites or (self.filters is not None and self.filters.favorites):
            self.refresh()
            return
        for page, photos in self.pages.items():
            for offset, photo in enumerate(photos):
                if photo.id in values and photo.favorite != values[photo.id]:
                    photo.favorite = values[photo.id]
                    index = self.index(page * PAGE_SIZE + offset)
                    self.dataChanged.emit(index, index)

    def refresh(self) -> None:
        """Refresh the current filtered catalog view asynchronously."""
        for job in self.jobs:
            job.cancel.set()
        self.generation += 1
        generation = self.generation
        self.beginResetModel()
        self.pages.clear()
        self.icons.clear()
        self.loading.clear()
        self.pending.clear()
        self.total = 0
        self.fetching = True
        self.endResetModel()
        query, favorites, sort, person_id = (
            self.query,
            self.favorites,
            self.sort_key,
            self.person_id,
        )
        filters, ranked_ids = self.filters, self.ranked_ids
        job = Job(
            lambda cancel, progress: (
                self.store.count(query, favorites, person_id, filters, ranked_ids),
                self.store.page(
                    0, PAGE_SIZE, query, favorites, sort, person_id, filters, ranked_ids
                ),
            )
        )

        def ready(result: tuple[int, list[Photo]]) -> None:
            """Apply a completed worker result only to the current view generation."""
            if generation != self.generation:
                return
            total, photos = result
            self.beginResetModel()
            self.total = total
            self.pages[0] = photos
            self.fetching = False
            self.endResetModel()
            self.totalChanged.emit(total)

        def failed(message: str) -> None:
            """Display the worker failure while retaining existing catalog data."""
            if generation == self.generation:
                self.fetching = False
                self.failure.emit(message)

        job.signals.result.connect(ready)
        job.signals.error.connect(failed)
        self.track(job, 5)


class PhotoDelegate(QStyledItemDelegate):
    """Reserve a full tile before its asynchronously loaded decoration exists.

    Stable dimensions keep the first empty icon from shrinking subsequent tiles.
    """

    def __init__(self, view: QListView) -> None:
        """Use the owning grid geometry so asynchronous icons cannot shrink row heights."""
        super().__init__(view)
        self.view = view

    def sizeHint(
        self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> QSize:
        """Reserve stable space for the thumbnail before icons arrive."""
        return self.view.gridSize()

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        """Paint a frameless, aspect-preserving thumbnail with selection, focus, and favorite cues."""
        tile = option.rect.adjusted(4, 3, -4, -3)
        palette = option.palette
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        focused = bool(option.state & QStyle.StateFlag.State_HasFocus)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        highlight = palette.color(QPalette.ColorRole.Highlight)
        outline = palette.color(QPalette.ColorRole.Link)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        icon = index.data(Qt.ItemDataRole.DecorationRole)
        image_rect: QtCore.QRect | None = None
        if isinstance(icon, QIcon) and not icon.isNull():
            pixmap = icon.pixmap(self.view.iconSize())
            if not pixmap.isNull():
                logical = (QtCore.QSizeF(pixmap.size()) / pixmap.devicePixelRatio()).toSize()
                scaled = logical.scaled(tile.size(), Qt.AspectRatioMode.KeepAspectRatio)
                image_rect = QtCore.QRect(QtCore.QPoint(), scaled)
                image_rect.moveCenter(tile.center())

        frame = image_rect if image_rect is not None else tile
        if selected or hovered or image_rect is None:
            fill = palette.color(
                QPalette.ColorRole.AlternateBase
                if (hovered or selected)
                else QPalette.ColorRole.Base
            )
            painter.setBrush(fill)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(frame.adjusted(-3, -3, 3, 3), 10, 10)

        if image_rect is not None:
            clip = QtGui.QPainterPath()
            clip.addRoundedRect(QtCore.QRectF(image_rect), 8, 8)
            painter.save()
            painter.setClipPath(clip)
            icon.paint(painter, image_rect)
            painter.restore()

        if selected:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QtGui.QPen(outline, 2.5))
            painter.drawRoundedRect(frame.adjusted(-2, -2, 2, 2), 9, 9)
        elif hovered:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QtGui.QPen(palette.color(QPalette.ColorRole.Mid), 1))
            painter.drawRoundedRect(frame.adjusted(-1, -1, 1, 1), 9, 9)

        if focused:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QtGui.QPen(outline, 1, Qt.PenStyle.DashLine))
            painter.drawRoundedRect(frame.adjusted(-4, -4, 4, 4), 11, 11)

        if index.data(VIDEO_ROLE):
            badge = QtCore.QRect(frame.left() + 6, frame.top() + 6, 24, 20)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor(18, 20, 19, 210))
            painter.drawRoundedRect(badge, 4, 4)
            painter.setBrush(Qt.GlobalColor.white)
            painter.drawPolygon(
                [
                    QtCore.QPoint(badge.left() + 9, badge.top() + 5),
                    QtCore.QPoint(badge.left() + 9, badge.bottom() - 4),
                    QtCore.QPoint(badge.right() - 6, badge.center().y()),
                ]
            )

        if index.data(FAVORITE_ROLE):
            badge = QtCore.QRect(frame.right() - 24, frame.top() + 6, 20, 20)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(highlight)
            painter.drawEllipse(badge)
            painter.setPen(palette.color(QPalette.ColorRole.HighlightedText))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, "★")
        painter.restore()


class PhotoGrid(QListView):
    """Lay out complete asynchronous thumbnails and support keyboard selection."""

    def __init__(self, model: PhotoModel) -> None:
        """Configure virtual icon layout, stable tile sizing, and keyboard/multiple selection."""
        super().__init__()
        self.setObjectName("photoGallery")
        self.setMouseTracking(True)
        self.setModel(model)
        self.setItemDelegate(PhotoDelegate(self))
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setLayoutMode(QListView.LayoutMode.Batched)
        self.setBatchSize(100)
        self.setUniformItemSizes(True)
        self.setSelectionMode(QListView.SelectionMode.ExtendedSelection)
        self.setVerticalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        self.clicked.connect(self.open_clicked_video)
        self.resize_thumbnails(160)

    def open_clicked_video(self, index: QModelIndex) -> None:
        """Activate a video on a plain click and leave modified clicks for selection."""
        if QApplication.keyboardModifiers() != Qt.KeyboardModifier.NoModifier:
            return
        model = index.model()
        if not isinstance(model, PhotoModel):
            return
        photo = model.photo_at(index.row())
        if photo is not None and photo.is_video:
            self.activated.emit(index)

    def resize_thumbnails(self, size: int) -> None:
        """Reserve balanced gutters and compact vertical spacing around rounded thumbnails."""
        self.setIconSize(QSize(size, size))
        self.setGridSize(QSize(size + 16, size + 8))
        self.scheduleDelayedItemsLayout()
