"""Browse local AI tag groups without changing catalog decisions."""

from PySide6.QtCore import QModelIndex, QSignalBlocker, Qt, QThreadPool, QTimer
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

from focal.core.jobs import Job
from focal.core.search import SearchFilters
from focal.services.tags import AutotagGroup, TagService
from focal.ui.photo_grid import PhotoGrid, PhotoModel
from focal.ui.photo_viewer import PhotoViewer


class AutotagsView(QWidget):
    """Pair a list of AI label groups with a paginated grid for the selected label."""

    def __init__(
        self,
        service: TagService,
        pool: QThreadPool,
        viewer_pool: QThreadPool,
        parent: QWidget | None = None,
    ) -> None:
        """Connect the group picker to background catalog queries and filtered navigation."""
        super().__init__(parent)
        self.service, self.pool, self.viewer_pool = service, pool, viewer_pool
        self.jobs: set[Job] = set()
        self.generation = 0
        self.visible_groups: list[AutotagGroup] = []
        self.live_refresh = QTimer(self)
        self.live_refresh.setInterval(1500)
        self.live_refresh.timeout.connect(self.refresh_indexed_tags)
        self.closing = False
        layout = QVBoxLayout(self)
        self.status = QLabel("Photos grouped by local AI labels")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        content = QHBoxLayout()
        layout.addLayout(content, 1)
        self.groups = QListWidget()
        self.groups.setAccessibleName("Automatic tag groups")
        self.groups.setMaximumWidth(220)
        self.groups.currentItemChanged.connect(self.select_group)
        content.addWidget(self.groups)
        self.model = PhotoModel(service.store, pool)
        self.model.failure.connect(self.show_error)
        self.grid = PhotoGrid(self.model)
        self.grid.setAccessibleName("Photos for selected automatic tag")
        self.grid.activated.connect(self.open_photo)
        self.grid.hide()
        content.addWidget(self.grid, 1)

    def track_indexing(self, job: Job) -> None:
        """Poll committed AI tag suggestions until this indexing job finishes."""
        self.live_refresh.start()
        job.signals.finished.connect(self.live_refresh.stop)

    def refresh_indexed_tags(self) -> None:
        """Refresh visible groups without queuing overlapping catalog reads."""
        if self.isVisible() and not self.jobs and not self.closing:
            self.reload(live=True)

    def reload(self, *, live: bool = False) -> None:
        """Load current group counts in a worker and ignore superseded results."""
        for old_job in self.jobs:
            old_job.cancel.set()
        self.generation += 1
        generation = self.generation
        job = Job(lambda cancel, progress: self.service.autotag_groups())

        def ready(groups: list[AutotagGroup]) -> None:
            """Keep the selected tag while it still has any visible photos."""
            if generation != self.generation:
                return
            if groups:
                self.status.setText("Photos grouped by local AI labels")
            elif self.live_refresh.isActive():
                self.status.setText("Indexing photos. Labels appear as suggestions are saved.")
            else:
                self.status.setText(
                    "No automatic tags yet. In Search & tag settings, enable tag suggestions "
                    "or adjust the tag similarity cutoff, then index your library."
                )
            if live and groups == self.visible_groups:
                return
            self.visible_groups = groups
            selected = self.groups.currentItem()
            selected_id = selected.data(Qt.ItemDataRole.UserRole) if selected else None
            selected_row = 0
            with QSignalBlocker(self.groups):
                self.groups.clear()
                for row, group in enumerate(groups):
                    item = QListWidgetItem(f"{group.name} · {group.count:,}")
                    item.setData(Qt.ItemDataRole.UserRole, group.id)
                    self.groups.addItem(item)
                    if selected_id == group.id:
                        selected_row = row
                self.groups.setCurrentRow(selected_row if groups else -1)
            self.select_group(self.groups.currentItem())

        def failed(message: str) -> None:
            """Report failures only for the current group query."""
            if generation == self.generation:
                self.show_error(message)

        job.signals.result.connect(ready)
        job.signals.error.connect(failed)
        job.signals.finished.connect(lambda: self.jobs.discard(job))
        self.jobs.add(job)
        self.pool.start(job)

    def select_group(self, item: QListWidgetItem | None) -> None:
        """Show the selected tag or clear the grid when there are no groups."""
        self.grid.setVisible(item is not None)
        if item is None:
            self.model.filters = None
            self.model.ranked_ids = ()
        else:
            self.model.filters = SearchFilters(autotag_id=item.data(Qt.ItemDataRole.UserRole))
            self.model.ranked_ids = None
        self.model.refresh()

    def open_photo(self, index: QModelIndex) -> None:
        """Navigate the entire selected group from the activated photo."""
        if index.isValid():
            viewer = PhotoViewer(
                [],
                index.row(),
                self.service.store,
                self.viewer_pool,
                self,
                browse=self.model.browse(),
            )
            viewer.exec()
            viewer.deleteLater()
            if not self.closing:
                self.model.refresh()

    def show_error(self, message: str) -> None:
        """Show a catalog query error inline while the view is still active."""
        if not self.closing:
            self.status.setText(message.strip().splitlines()[-1])

    def shutdown(self) -> None:
        """Cancel outstanding work and prevent late results from rebuilding the groups."""
        self.closing = True
        self.live_refresh.stop()
        self.generation += 1
        for job in self.jobs | self.model.jobs:
            job.cancel.set()
