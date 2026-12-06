"""Browse a cancellable local selection of visually striking and varied photos."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import CancelledError

from PySide6.QtCore import QModelIndex, QThreadPool, QTimer
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from focal.ai.explore import ExploreResult
from focal.core.jobs import Job
from focal.database.store import Store
from focal.ui.photo_grid import PhotoGrid, PhotoModel
from focal.ui.photo_viewer import PhotoViewer


class ExploreView(QWidget):
    """Display the ranked gallery without loading a second semantic model."""

    def __init__(
        self,
        store: Store,
        pool: QThreadPool,
        viewer_pool: QThreadPool,
        semantic_pool: QThreadPool,
        rank: Callable[[threading.Event, bool], ExploreResult | None],
        parent: QWidget | None = None,
        *,
        live_worker: Callable[[], QThreadPool | None] = lambda: None,
    ) -> None:
        """Bind ranking to the semantic worker or its read pool during active indexing."""
        super().__init__(parent)
        self.store, self.viewer_pool, self.semantic_pool = store, viewer_pool, semantic_pool
        self.rank, self.live_worker = rank, live_worker
        self.refresh_pending = False
        self.jobs: set[Job] = set()
        self.closing = False

        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        heading = QLabel("Explore")
        heading.setStyleSheet("font-size:24px; font-weight:600; padding:10px")
        header.addWidget(heading, 1)
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.reload)
        header.addWidget(self.refresh_button)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel)
        header.addWidget(self.cancel_button)
        layout.addLayout(header)

        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.model = PhotoModel(store, pool)
        self.model.ranked_ids = ()
        self.model.failure.connect(self.error)
        self.grid = PhotoGrid(self.model)
        self.grid.setAccessibleName("Explore photo results")
        self.grid.activated.connect(self.open_photo)
        layout.addWidget(self.grid, 1)

    def reload(self) -> None:
        """Keep prior results until the shared model or live reader returns one ranking."""
        if self.closing:
            return
        if self.jobs:
            self.refresh_pending = True
            return
        live_pool = self.live_worker()
        live = live_pool is not None

        def execute(
            cancel: threading.Event, progress: Callable[[str], None]
        ) -> ExploreResult | None:
            """Rank indexed photos locally while letting cancellation complete without an error."""
            try:
                return self.rank(cancel, live)
            except CancelledError:
                return None

        job = Job(execute)

        def ready(result: ExploreResult | None) -> None:
            """Publish a complete ranking, including any temporary CPU fallback."""
            if job.cancel.is_set() or self.closing:
                return
            hits = result.hits if result else []
            self.model.ranked_ids = tuple(hit.photo_id for hit in hits)
            self.model.refresh()
            if result is None:
                message = "Enable a local semantic model in Search & tag settings."
            elif not hits:
                message = (
                    "Waiting for the first indexed photos…"
                    if live
                    else "Index photos in Search to browse them here."
                )
            else:
                message = f"{len(hits):,} photos ranked by estimated visual appeal and variety."
                if live:
                    message += " Showing photos indexed so far."
            if result and result.fallback_reason:
                message += f" Explore used CPU. {result.fallback_reason}"
            self.status.setText(message)

        def finished() -> None:
            """Restore the controls after a successful, failed or cancelled refresh."""
            self.jobs.discard(job)
            self.refresh_button.setEnabled(not self.closing)
            self.cancel_button.setEnabled(False)
            if job.cancel.is_set() and not self.closing:
                self.status.setText("Explore refresh cancelled.")
            if self.refresh_pending and not self.closing:
                self.refresh_pending = False
                QTimer.singleShot(0, self.reload)

        self.status.setText("Ranking indexed photos…")
        self.refresh_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.jobs.add(job)
        job.signals.result.connect(ready)
        job.signals.error.connect(self.error)
        job.signals.finished.connect(finished)
        (live_pool or self.semantic_pool).start(job)

    def error(self, message: str) -> None:
        """Display a local ranking or gallery failure with its actionable detail."""
        if not self.closing:
            self.status.setText(message.strip().splitlines()[-1])

    def cancel(self) -> None:
        """Cancel a queued or running ranking at its next checkpoint."""
        self.refresh_pending = False
        for job in self.jobs:
            job.cancel.set()

    def open_photo(self, index: QModelIndex) -> None:
        """Navigate the current Explore ranking from the activated photo."""
        if index.isValid():
            viewer = PhotoViewer(
                [], index.row(), self.store, self.viewer_pool, self, browse=self.model.browse()
            )
            viewer.exec()
            viewer.deleteLater()
            self.model.refresh()

    def shutdown(self) -> None:
        """Stop new ranking work and cancel any pending Explore refresh."""
        self.closing = True
        self.cancel()
