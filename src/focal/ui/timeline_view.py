"""Browse capture years and months alongside paginated day sections."""

from __future__ import annotations

import threading
from collections.abc import Callable
from itertools import groupby

from PySide6.QtCore import QDate, QLocale, QModelIndex, QSignalBlocker, Qt, QThreadPool
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from focal.core.jobs import Job
from focal.core.search import SearchFilters
from focal.database.store import Photo, Store
from focal.services.library import Collection, LibraryService
from focal.ui.photo_grid import PhotoGrid, PhotoModel
from focal.ui.photo_viewer import PhotoViewer

YEARS_PER_PAGE = 20
PHOTOS_PER_PAGE = 100


def date_label(key: str, pattern: str) -> str:
    """Format a normalized capture prefix in the desktop locale."""
    date = QDate.fromString(key, "yyyy:MM:dd")
    return QLocale().toString(date, pattern) if date.isValid() else "Unknown capture date"


class DayGrid(PhotoGrid):
    """Display one day segment without an inner scrollbar."""

    def __init__(self, model: PhotoModel, thumbnail_size: int) -> None:
        """Use the shared thumbnail grid and let the enclosing timeline scroll."""
        super().__init__(model)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.resize_thumbnails(thumbnail_size)

    def resize_thumbnails(self, size: int) -> None:
        """Resize the tiles and reserve enough height for all rows."""
        super().resize_thumbnails(size)
        self.fit_rows()

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Reflow the photo rows when the available width changes."""
        super().resizeEvent(event)
        self.fit_rows()

    def fit_rows(self) -> None:
        """Set the section height from its actual width and tile dimensions."""
        tile = self.gridSize()
        columns = max(1, self.viewport().width() // tile.width())
        model = self.model()
        count = model.rowCount() if model is not None else 0
        self.setFixedHeight(((count + columns - 1) // columns) * tile.height())


class TimelineView(QWidget):
    """Show an expandable date tree and bounded pages of caption-free photos by day."""

    def __init__(
        self, store: Store, pool: QThreadPool, viewer_pool: QThreadPool, parent: QWidget
    ) -> None:
        """Bind the timeline to local catalog queries and the shared viewer pool."""
        super().__init__(parent)
        self.store, self.pool, self.viewer_pool = store, pool, viewer_pool
        self.library = LibraryService(store)
        self.jobs: set[Job] = set()
        self.tree_job: Job | None = None
        self.photo_job: Job | None = None
        self.closing = False
        self.year_offset = self.photo_offset = 0
        self.thumbnail_size = 160
        self.capture_prefix: str | None = None
        self.days: list[tuple[DayGrid, PhotoModel]] = []
        layout = QVBoxLayout(self)
        body = QHBoxLayout()
        navigation = QVBoxLayout()
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setAccessibleName("Timeline years and months")
        self.tree.setUniformRowHeights(True)
        self.tree.setFixedWidth(168)
        self.tree.setStyleSheet(
            "QTreeWidget { border: 1px solid palette(mid); border-radius: 8px; padding: 4px; }"
            "QTreeWidget:focus { border-color: palette(highlight); }"
            "QTreeWidget::item { padding: 4px 2px; }"
        )
        self.tree.currentItemChanged.connect(self.select_date)
        navigation.addWidget(self.tree, 1)
        year_paging = QHBoxLayout()
        self.newer_years = QPushButton("Newer")
        self.newer_years.setAccessibleName("Newer years")
        self.newer_years.clicked.connect(lambda: self.page_years(-1))
        self.older_years = QPushButton("Older")
        self.older_years.setAccessibleName("Older years")
        self.older_years.clicked.connect(lambda: self.page_years(1))
        for button in (self.newer_years, self.older_years):
            button.setEnabled(False)
            year_paging.addWidget(button)
        navigation.addLayout(year_paging)
        body.addLayout(navigation)
        photos = QVBoxLayout()
        controls = QHBoxLayout()
        self.status = QLabel()
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        controls.addWidget(self.status, 1)
        self.previous = QPushButton("Previous")
        self.previous.setAccessibleName("Previous photo page")
        self.previous.clicked.connect(lambda: self.page_photos(-1))
        self.next = QPushButton("Next")
        self.next.setAccessibleName("Next photo page")
        self.next.clicked.connect(lambda: self.page_photos(1))
        for button in (self.previous, self.next):
            button.setEnabled(False)
            controls.addWidget(button)
        photos.addLayout(controls)
        self.photo_scroll = QScrollArea()
        self.photo_scroll.setWidgetResizable(True)
        self.photo_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.photo_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.sections = QVBoxLayout()
        content = QWidget()
        content.setLayout(self.sections)
        self.sections.addStretch()
        self.photo_scroll.setWidget(content)
        photos.addWidget(self.photo_scroll, 1)
        body.addLayout(photos, 1)
        layout.addLayout(body, 1)

    def track(self, job: Job) -> None:
        """Retain catalog query and edit jobs until their queued completion."""
        self.jobs.add(job)
        job.signals.finished.connect(lambda: self.jobs.discard(job))
        self.pool.start(job)

    def reload(self) -> None:
        """Refresh the year tree and photos, preserving the selected period when available."""
        if self.closing:
            return
        if self.tree_job is not None:
            self.tree_job.cancel.set()
        offset = self.year_offset
        self.newer_years.setEnabled(False)
        self.older_years.setEnabled(False)

        def read(
            cancel: threading.Event, progress: Callable[[str], None]
        ) -> tuple[list[Collection], list[Collection]]:
            """Fetch one page of years and its month children off the GUI thread."""
            years = self.library.timeline("Year", offset, YEARS_PER_PAGE + 1)
            keys = tuple(year.key for year in years[:YEARS_PER_PAGE] if year.key)
            months = self.library.timeline("Month", limit=12 * YEARS_PER_PAGE, years=keys)
            return years, months

        job = Job(read)
        self.tree_job = job

        def ready(result: tuple[list[Collection], list[Collection]]) -> None:
            """Publish the latest tree and refresh the corresponding date scope."""
            if self.tree_job is not job or self.closing:
                return
            self.tree_job = None
            years, months = result
            if not years and offset:
                self.year_offset = max(0, offset - YEARS_PER_PAGE)
                self.reload()
                return
            previous = self.capture_prefix
            expanded = {
                item.data(0, Qt.ItemDataRole.UserRole)
                for i in range(self.tree.topLevelItemCount())
                if (item := self.tree.topLevelItem(i)) is not None and item.isExpanded()
            }
            if not self.tree.topLevelItemCount() and years:
                expanded.add(years[0].key)
            with QSignalBlocker(self.tree):
                self.tree.clear()
                all_dates = QTreeWidgetItem(self.tree, ["All dates"])
                selected = all_dates
                branches: dict[str, QTreeWidgetItem] = {}
                for year in years[:YEARS_PER_PAGE]:
                    branch = QTreeWidgetItem(self.tree, [year.title])
                    branch.setData(0, Qt.ItemDataRole.UserRole, year.key)
                    branches[year.key] = branch
                    if year.key == previous:
                        selected = branch
                for month in months:
                    branch = branches[month.key[:4]]
                    child = QTreeWidgetItem(branch, [date_label(month.key + ":01", "MMMM")])
                    child.setData(0, Qt.ItemDataRole.UserRole, month.key)
                    if month.key == previous:
                        selected = child
                        expanded.add(month.key[:4])
                for key in expanded & branches.keys():
                    branches[key].setExpanded(True)
                self.tree.setCurrentItem(selected)
            self.newer_years.setEnabled(offset > 0)
            self.older_years.setEnabled(len(years) > YEARS_PER_PAGE)
            self.select_date(selected)

        job.signals.result.connect(ready)
        job.signals.error.connect(self.error)
        self.track(job)

    def page_years(self, step: int) -> None:
        """Browse another page of year branches."""
        self.year_offset = max(0, self.year_offset + step * YEARS_PER_PAGE)
        self.reload()

    def select_date(self, item: QTreeWidgetItem | None) -> None:
        """Browse all photos in the selected year or month, beginning with its latest day."""
        if item is None or self.closing:
            return
        key = item.data(0, Qt.ItemDataRole.UserRole)
        prefix = key if isinstance(key, str) else None
        if prefix != self.capture_prefix:
            self.photo_offset = 0
        self.capture_prefix = prefix
        self.load_photos()

    def page_photos(self, step: int) -> None:
        """Move one page within the currently selected date scope."""
        self.photo_offset = max(0, self.photo_offset + step * PHOTOS_PER_PAGE)
        self.load_photos()

    def load_photos(self) -> None:
        """Fetch a bounded slice of the selected period without blocking navigation."""
        if self.closing:
            return
        if self.photo_job is not None:
            self.photo_job.cancel.set()
        filters = SearchFilters(capture_prefix=self.capture_prefix)
        offset = self.photo_offset
        self.clear_days()
        self.status.setText("Loading photos…")
        job = Job(
            lambda cancel, progress: self.store.page(offset, PHOTOS_PER_PAGE + 1, filters=filters)
        )
        self.photo_job = job

        def ready(records: list[Photo]) -> None:
            """Build date headings and thumbnail grids from the current page only."""
            if self.photo_job is not job or self.closing:
                return
            self.photo_job = None
            if not records and offset:
                self.photo_offset = max(0, offset - PHOTOS_PER_PAGE)
                self.load_photos()
                return
            rows = records[:PHOTOS_PER_PAGE]
            start = offset
            for key, group in groupby(rows, key=lambda photo: photo.capture[:10]):
                day = list(group)
                self.add_day(key, day, start, filters)
                start += len(day)
            self.status.setText(f"Photos {offset + 1:,}–{start:,}" if rows else "No photos")
            self.previous.setEnabled(offset > 0)
            self.next.setEnabled(len(records) > PHOTOS_PER_PAGE)

        job.signals.result.connect(ready)
        job.signals.error.connect(self.error)
        self.track(job)

    def add_day(self, key: str, photos: list[Photo], offset: int, filters: SearchFilters) -> None:
        """Insert a date heading and a grid linked to its absolute viewer position."""
        heading = date_label(key, "dddd, d MMMM yyyy")
        title = QLabel(heading)
        title.setStyleSheet("font-size: 16px; font-weight: 600; padding: 8px 4px")
        self.sections.insertWidget(self.sections.count() - 1, title)
        model = PhotoModel(self.store, self.pool, photos)
        grid = DayGrid(model, self.thumbnail_size)
        grid.setAccessibleName(f"Photos for {heading}")
        grid.activated.connect(lambda index: self.open_photo(index, offset, filters))
        self.sections.insertWidget(self.sections.count() - 1, grid)
        self.days.append((grid, model))

    def clear_days(self) -> None:
        """Cancel obsolete thumbnails and release the widgets and cache for the previous page."""
        for _, model in self.days:
            model.generation += 1
            for job in model.jobs:
                job.cancel.set()
            model.icons.clear()
        self.days.clear()
        while self.sections.count() > 1:
            item = self.sections.takeAt(0)
            if item is not None and (widget := item.widget()) is not None:
                widget.hide()
                widget.deleteLater()
        self.photo_scroll.verticalScrollBar().setValue(0)
        for button in (self.previous, self.next):
            button.setEnabled(False)

    def resize_thumbnails(self, size: int) -> None:
        """Apply the shared thumbnail-size preference to every displayed day."""
        self.thumbnail_size = size
        for grid, _ in self.days:
            grid.resize_thumbnails(size)

    def open_photo(self, index: QModelIndex, day_offset: int, filters: SearchFilters) -> None:
        """Open the viewer across all photos in scope, including other pages and date sections."""
        if index.isValid():
            viewer = PhotoViewer(
                [],
                day_offset + index.row(),
                self.store,
                self.viewer_pool,
                self,
                browse={"filters": filters},
            )
            viewer.exec()
            viewer.deleteLater()
            self.load_photos()

    def error(self, message: str) -> None:
        """Show a local catalog error in the Timeline status area."""
        if not self.closing:
            self.status.setText(message.strip().splitlines()[-1])

    def shutdown(self) -> None:
        """Stop accepting results and cancel queued date and thumbnail queries."""
        self.closing = True
        for job in (self.tree_job, self.photo_job):
            if job is not None:
                job.cancel.set()
        self.clear_days()
