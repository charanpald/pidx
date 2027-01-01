"""Combine local semantic relevance with authoritative metadata filters."""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import replace
from pathlib import Path

from PySide6 import QtWidgets
from PySide6.QtCore import QThreadPool, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from focal.ai.embeddings import (
    EmbeddingProvider,
    OpenCLIPProvider,
    SemanticConfig,
    SemanticCUDAUnavailable,
    load_semantic_config,
    missing_semantic_dependencies,
    save_semantic_config,
)
from focal.ai.explore import ExploreResult
from focal.ai.model_catalog import (
    CLIP_CHECKPOINTS,
    CLIP_VIT_L14,
    CheckpointManager,
    DownloadProgress,
)
from focal.ai.semantic_search import SemanticService
from focal.ai.vector_index import SearchHit, check_cancel
from focal.core.job_journal import JobJournal
from focal.core.jobs import Job
from focal.core.search import SearchFilters
from focal.ui.photo_grid import PhotoGrid, PhotoModel
from focal.ui.semantic_settings import SemanticSettings

REFINEMENT_LIMIT = 50


class SearchView(QWidget):
    """Present local concept search and independent structured catalog filters."""

    tagsChanged = Signal()
    configurationChanged = Signal()
    indexingStarted = Signal(object)
    indexControlsChanged = Signal(bool, bool, str)

    def __init__(
        self,
        service: SemanticService,
        thumbnail_pool: QThreadPool,
        parent: QtWidgets.QWidget | None = None,
        provider_factory: Callable[[SemanticConfig], EmbeddingProvider] = OpenCLIPProvider,
    ) -> None:
        """Bind paired local encoding and filtered browsing to dedicated serialized work."""
        super().__init__(parent)
        self.service, self.provider_factory = service, provider_factory
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.live_pool = QThreadPool(self)
        self.live_pool.setMaxThreadCount(1)
        self.live_timer = QTimer(self)
        self.live_timer.setSingleShot(True)
        self.live_timer.setInterval(3000)
        self.live_timer.timeout.connect(self.refresh_live_search)
        self.live_query: tuple[str, SearchFilters, int, SemanticConfig] | None = None
        self.live_dirty = False
        self.search_job: Job | None = None
        self.refinement_query = ""
        self.jobs: set[Job] = set()
        self.running: Job | None = None
        self.index_job: Job | None = None
        self.index_paused = False
        self.index_failure = ""
        self.provider_result: tuple[EmbeddingProvider, str] | None = None
        self.provider_key: tuple = ()
        self.config = SemanticConfig()
        self.missing: list[str] = []
        self.loaded_config = False
        self.closing = False
        self.pending_index = False
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        heading = QLabel("Search your photos")
        heading.setProperty("role", "pageHeading")
        layout.addWidget(heading)
        controls = QHBoxLayout()
        self.settings_button = QPushButton("Search && tag settings…")
        self.settings_button.clicked.connect(self.settings)
        controls.addWidget(self.settings_button)
        self.index_button = QPushButton("Index library")
        self.index_button.clicked.connect(self.request_index)
        controls.addWidget(self.index_button)
        self.rebuild_button = QPushButton("Rebuild vector index")
        self.rebuild_button.clicked.connect(self.rebuild)
        controls.addWidget(self.rebuild_button)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel)
        controls.addWidget(self.cancel_button)
        controls.addStretch()
        layout.addLayout(controls)
        query_row = QHBoxLayout()
        self.query = QLineEdit()
        self.query.setObjectName("searchQuery")
        self.query.setPlaceholderText("Concepts: dogs playing on a beach, sunset over mountains…")
        self.query.returnPressed.connect(self.execute_search)
        query_row.addWidget(self.query, 1)
        self.search_button = QPushButton("Search")
        self.search_button.setObjectName("searchSubmit")
        self.search_button.setProperty("active", True)
        self.search_button.clicked.connect(self.execute_search)
        query_row.addWidget(self.search_button)
        self.refine_button = QPushButton("Refine results")
        self.refine_button.setToolTip("Rerank up to 50 current results with local ViT-L/14")
        self.refine_button.clicked.connect(self.refine_results)
        query_row.addWidget(self.refine_button)
        self.limit = QSpinBox()
        self.limit.setRange(1, 1000)
        self.limit.setValue(200)
        self.limit.setSuffix(" results")
        query_row.addWidget(self.limit)
        layout.addLayout(query_row)
        self.filters_toggle = QPushButton("Structured filters")
        self.filters_toggle.setCheckable(True)
        layout.addWidget(self.filters_toggle)
        self.filters_group = QWidget()
        form = QFormLayout(self.filters_group)
        self.person = QLineEdit()
        self.person.setPlaceholderText("Exact person name, for example Alice")
        form.addRow("Person", self.person)
        self.after = QLineEdit()
        self.after.setPlaceholderText("YYYY-MM-DD, inclusive")
        self.before = QLineEdit()
        self.before.setPlaceholderText("YYYY-MM-DD, inclusive")
        row = QHBoxLayout()
        row.addWidget(self.after)
        row.addWidget(self.before)
        form.addRow("Capture dates", row)
        self.location = QLineEdit()
        self.location.setPlaceholderText("South, west, north, east")
        self.location.setToolTip("Enter four comma-separated latitude/longitude bounds in degrees.")
        form.addRow("GPS bounds", self.location)
        self.tags = QLineEdit()
        self.tags.setPlaceholderText("Accepted/manual tags, comma separated (all must match)")
        form.addRow("Tags", self.tags)
        self.caption = QLineEdit()
        self.caption.setPlaceholderText("Words in saved captions")
        form.addRow("Caption contains", self.caption)
        self.ocr_text = QLineEdit()
        self.ocr_text.setAccessibleName("Recognized text contains")
        self.ocr_text.setPlaceholderText("Words or numbers found in images")
        self.ocr_text.returnPressed.connect(self.execute_search)
        form.addRow("Recognized text contains", self.ocr_text)
        self.camera = QLineEdit()
        self.camera.setPlaceholderText("Camera make/model contains")
        form.addRow("Camera", self.camera)
        self.album = QLineEdit()
        self.album.setPlaceholderText("Exact album name")
        form.addRow("Album", self.album)
        self.favorites = QCheckBox("Favorites only")
        form.addRow(self.favorites)
        layout.addWidget(self.filters_group)
        self.filters_group.setVisible(False)
        self.filters_toggle.toggled.connect(self.filters_group.setVisible)
        self.status = QLabel("Loading semantic settings…")
        self.status.setWordWrap(True)
        self.status.setProperty("role", "mutedText")
        layout.addWidget(self.status)
        self.model = PhotoModel(service.store, thumbnail_pool)
        self.model.ranked_ids = ()
        self.model.failure.connect(self.error)
        self.grid = PhotoGrid(self.model)
        layout.addWidget(self.grid, 1)
        job = Job(
            lambda cancel, progress: (
                load_semantic_config(service.store),
                missing_semantic_dependencies() if provider_factory is OpenCLIPProvider else [],
            )
        )

        def ready(result: tuple[SemanticConfig, list[str]]) -> None:
            """Apply a completed worker result only to the current view generation."""
            self.config, self.missing = result
            self.loaded_config = True
            self.status.setText(
                "Ready. Enter a concept or leave it blank to search metadata filters."
                if self.config.enabled and not self.missing
                else "Concept search needs a configured local model. Metadata filters work without one. "
                + (
                    "Missing: "
                    + ", ".join(self.missing)
                    + (
                        ". Use a Python installation or an AI-enabled standalone build."
                        if getattr(sys, "frozen", False)
                        else ""
                    )
                    if self.missing
                    else "Open Search & tag settings."
                )
            )

        job.signals.result.connect(ready)
        self.track(job)
        self.model.refresh()

    def track(
        self, job: Job, running: bool = False, indexing: bool = False, live: bool = False
    ) -> None:
        """Retain worker references and connect completion, failure, and UI-state handlers."""
        self.jobs.add(job)
        if running:
            self.running = job
        if indexing:
            self.index_job = job
        job.signals.error.connect(self.index_error if indexing else self.error)

        def finished() -> None:
            """Release completed worker state and update the available controls."""
            self.jobs.discard(job)
            if self.running is job:
                self.running = None
            if self.index_job is job:
                self.index_job = None
                self.tagsChanged.emit()
                if self.live_query is not None and self.search_job is None:
                    QTimer.singleShot(0, self.refresh_live_search)
            if self.search_job is job:
                self.search_job = None
                if self.live_query is not None:
                    if self.index_job is None:
                        QTimer.singleShot(0, self.refresh_live_search)
                    elif self.live_dirty:
                        self.live_timer.start()
            self.update_controls()
            if (
                self.pending_index
                and self.running is None
                and self.search_job is None
                and not self.closing
            ):
                self.pending_index = False
                QTimer.singleShot(0, self.request_index)

        job.signals.finished.connect(finished)
        (self.live_pool if live else self.pool).start(job)
        self.update_controls()

    def update_controls(self) -> None:
        """Enable controls only when their required configuration and workers are ready."""
        busy = bool(self.jobs)
        ready = self.loaded_config and self.config.enabled and not self.missing and not self.closing
        configure = self.loaded_config and not busy and not self.closing
        index = ready and not busy and not self.index_paused
        self.settings_button.setEnabled(configure)
        self.index_button.setEnabled(index)
        self.rebuild_button.setEnabled(index)
        self.search_button.setEnabled(
            self.loaded_config
            and not self.closing
            and self.search_job is None
            and (not busy or self.index_job is not None)
        )
        self.refine_button.setEnabled(
            ready
            and not busy
            and bool(self.refinement_query)
            and self.config.architecture in {"ViT-B-16", "ViT-B-32"}
        )
        self.cancel_button.setEnabled(self.running is not None or self.search_job is not None)
        index_status = self.index_failure
        if self.missing:
            index_status = (
                "Install the local semantic runtime to index photos. Missing: "
                + ", ".join(self.missing)
            )
        elif self.index_paused and self.config.enabled:
            index_status = "AI indexing is paused. Choose File → Resume AI indexing."
        elif self.index_job is not None and not index_status:
            index_status = "Indexing photos with the local semantic model…"
        self.indexControlsChanged.emit(configure, index, index_status)

    def error(self, message: str) -> None:
        """Report an operation failure without modifying original photos."""
        if not self.closing:
            self.status.setText(
                "Operation failed; existing vectors and user organization are retained."
            )
            QMessageBox.warning(self, "Local search", message.strip().splitlines()[-1])

    def index_error(self, message: str) -> None:
        """Report background object indexing failures in Search without opening a dialog."""
        if not self.closing:
            self.index_failure = "Object indexing failed. " + message.strip().splitlines()[-1]
            self.status.setText(self.index_failure)
            self.update_controls()

    def set_index_paused(self, paused: bool) -> None:
        """Pause index work without interrupting searches against completed results."""
        self.index_paused = paused
        if paused:
            self.pending_index = False
            if self.index_job is not None:
                self.cancel_job(self.index_job, resume=True)
        self.update_controls()

    def settings(self, *, parent: QWidget | None = None) -> None:
        """Open provider setup and serialize any accepted configuration changes."""
        root = self.service.assets.parent / "models"
        managers = tuple(CheckpointManager(root, preset) for preset in CLIP_CHECKPOINTS)
        dialog = SemanticSettings(self.config, managers, parent or self)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        config = dialog.config
        job = Job(lambda cancel, progress: save_semantic_config(self.service.store, config))

        def ready(_: object) -> None:
            """Apply a completed worker result only to the current view generation."""
            self.config = config
            self.refinement_query = ""
            self.index_failure = ""
            self.provider_result = None
            self.provider_key = ()
            self.status.setText("Search and tag settings saved.")
            self.request_index()
            self.configurationChanged.emit()

        job.signals.result.connect(ready)
        self.track(job)

    def get_provider(
        self, config: SemanticConfig, cancel: threading.Event
    ) -> tuple[EmbeddingProvider, str]:
        """Return the shared provider and a fallback reason if CUDA is unavailable."""
        key: tuple
        if self.provider_factory is OpenCLIPProvider:
            stat = Path(config.checkpoint).stat()
            key = (
                config.architecture,
                config.checkpoint,
                config.device,
                stat.st_size,
                stat.st_mtime_ns,
            )
        else:
            key = (config.architecture, config.checkpoint, config.device)
        with self.service.inference_lock:
            check_cancel(cancel)
            cached = self.provider_result
            if cached is not None and self.provider_key == key:
                return cached
            reason = ""
            try:
                provider = self.provider_factory(config)
            except SemanticCUDAUnavailable as error:
                if config.device != "CUDA":
                    raise
                check_cancel(cancel)
                reason = str(error)
                provider = self.provider_factory(replace(config, device="CPU"))
            resolved = provider, reason
            self.provider_result = resolved
            self.provider_key = key
            return resolved

    def rank_explore(self, cancel: threading.Event, live: bool = False) -> ExploreResult | None:
        """Rank on the configured device or temporarily use CPU when PyTorch lacks CUDA."""
        config = load_semantic_config(self.service.store)
        if not config.enabled:
            return None
        if self.provider_factory is OpenCLIPProvider and missing_semantic_dependencies():
            return None
        provider, reason = self.get_provider(config, cancel)
        return ExploreResult(self.service.explore(provider, cancel, live=live), reason)

    def request_index(self) -> None:
        """Queue enabled local indexing after current work finishes."""
        if (
            self.closing
            or self.index_paused
            or not self.loaded_config
            or not self.config.enabled
            or self.missing
        ):
            return
        if self.running is not None or self.search_job is not None:
            self.pending_index = True
            return
        config = self.config
        self.index_failure = ""

        def execute(
            cancel: threading.Event, progress: Callable[[str], None]
        ) -> tuple[int, int, str] | None:
            """Index with the selected provider inside the durable, cancellable job."""

            def index(report: Callable[[str], None]) -> tuple[int, int, str]:
                """Report any CPU fallback and return processing counts for job history."""
                provider, reason = self.get_provider(config, cancel)
                if reason:
                    report(f"Using CPU. {reason}")
                processed, errors = self.service.index(
                    provider, config, cancel, report, photo_progress=report_photos
                )
                return processed, errors, reason

            try:
                return JobJournal(self.service.store).execute(
                    "semantic_index", "library", {}, cancel, index, progress
                )
            except CancelledError:
                return None

        job = Job(execute)
        report_photos = job.signals.indexing.emit
        job.signals.progress.connect(self.show_index_status)

        def ready(result: tuple[int, int, str] | None) -> None:
            """Report completion, including the effective device if the run used CPU."""
            if job.cancel.is_set() and job.cancel.resume_on_restart:
                self.show_index_status("Object indexing paused; completed photos are saved.")
                return
            if result is None or job.cancel.is_set():
                self.show_index_status("Indexing cancelled; completed photos are saved.")
                return
            processed, errors, reason = result
            message = f"Index complete: {processed} photos processed, {errors} errors. Browse matches in Autotags."
            self.show_index_status(message + (f" Used CPU. {reason}" if reason else ""))

        job.signals.result.connect(ready)
        self.status.setText("Loading the local model / indexing images…")
        self.indexingStarted.emit(job)
        self.track(job, running=True, indexing=True)

    def rebuild(self) -> None:
        """Rebuild the persistent vector snapshot from authoritative saved embeddings."""
        if self.index_paused or self.running or not self.config.enabled or self.missing:
            return
        config = self.config
        self.index_failure = ""

        def execute(cancel: threading.Event, progress: Callable[[str], None]) -> str | None:
            """Rebuild the saved index using the shared runtime provider's fingerprint."""

            def rebuild_index(report: Callable[[str], None]) -> str:
                """Rebuild the compatible vector snapshot and return any fallback reason."""
                provider, reason = self.get_provider(config, cancel)
                self.service.rebuild(provider.model_id, cancel)
                return reason

            try:
                report_photos("Building vector index", 0, 0)
                return JobJournal(self.service.store).execute(
                    "semantic_rebuild", "library", {}, cancel, rebuild_index, progress
                )
            except CancelledError:
                return None

        job = Job(execute)
        report_photos = job.signals.indexing.emit

        def ready(reason: str | None) -> None:
            """Summarize the rebuild and surface the effective device when it fell back."""
            if reason is None or job.cancel.is_set():
                self.show_index_status("Rebuild cancelled.")
                return
            message = "Vector index rebuilt from stored embeddings."
            self.show_index_status(message + (f" Used CPU. {reason}" if reason else ""))

        job.signals.result.connect(ready)
        self.status.setText("Rebuilding persistent vector index…")
        self.indexingStarted.emit(job)
        self.track(job, running=True, indexing=True)

    def show_index_status(self, message: str) -> None:
        """Keep query feedback visible while an active search receives live results."""
        if self.live_query is not None:
            self.live_dirty = True
            if self.search_job is None and not self.live_timer.isActive():
                self.live_timer.start()
        elif self.search_job is None:
            self.status.setText(message)

    def read_filters(self) -> SearchFilters:
        """Read and validate structured metadata constraints independently of relevance."""
        bounds = None
        if location := self.location.text().strip():
            try:
                south, west, north, east = (float(value) for value in location.split(","))
            except ValueError as error:
                raise ValueError(
                    "Enter GPS bounds as four numbers: south, west, north, east."
                ) from error
            bounds = (south, west, north, east)
        filters = SearchFilters(
            geo_bounds=bounds,
            person=self.person.text().strip(),
            after=self.after.text().strip(),
            before=self.before.text().strip(),
            tags=tuple(s.strip() for s in self.tags.text().split(",") if s.strip()),
            camera=self.camera.text().strip(),
            album=self.album.text().strip(),
            favorites=self.favorites.isChecked(),
            caption=self.caption.text().strip(),
            ocr_text=self.ocr_text.text().strip(),
        )
        filters.validate()
        return filters

    def execute_search(self) -> None:
        """Run a cancellable local query and publish ranked, filtered catalog IDs."""
        if self.search_job is not None or not self.loaded_config or self.closing:
            return
        try:
            filters = self.read_filters()
        except ValueError as error:
            self.error(str(error))
            return
        query, limit, config = self.query.text().strip(), self.limit.value(), self.config
        if query and (not config.enabled or self.missing):
            self.status.setText(
                "Configure and enable a local semantic model first, or clear the concept to use metadata filters."
            )
            return

        self.live_timer.stop()
        self.refinement_query = ""
        self.live_dirty = False
        self.live_query = (query, filters, limit, config) if query and self.index_job else None
        self.status.setText("Searching locally…")
        self.start_search(query, filters, limit, config, live=self.index_job is not None)

    def refresh_live_search(self) -> None:
        """Refresh the active query and include the last committed batch at completion."""
        if self.live_query is None or self.search_job is not None or self.closing:
            return
        self.live_timer.stop()
        self.live_dirty = False
        request = self.live_query
        live = self.index_job is not None
        if not live:
            self.live_query = None
        self.start_search(*request, live=True)

    def start_search(
        self, query: str, filters: SearchFilters, limit: int, config: SemanticConfig, *, live: bool
    ) -> None:
        """Run search outside the index queue when reading directly from saved embeddings."""
        updating = self.index_job is not None

        def execute(
            cancel: threading.Event, progress: Callable[[str], None]
        ) -> tuple[list[SearchHit], str] | None:
            """Return matching photos and any model device fallback from the worker."""
            try:
                if not query:
                    hits = [
                        SearchHit(photo.id, 0.0)
                        for photo in self.service.store.page(limit=limit, filters=filters)
                    ]
                    return hits, ""
                provider, reason = self.get_provider(config, cancel)
                return (
                    self.service.search(provider, query, filters, cancel, limit, live=live),
                    reason,
                )
            except CancelledError:
                return None

        job = Job(execute)

        def ready(result: tuple[list[SearchHit], str] | None) -> None:
            """Apply a completed worker result only to the current view generation."""
            if result is None or job.cancel.is_set() or self.closing:
                return
            hits, reason = result
            self.refinement_query = query if hits else ""
            ids = tuple(hit.photo_id for hit in hits)
            scores = {hit.photo_id: hit.score for hit in hits} if query else {}
            if (
                filters != self.model.filters
                or ids != self.model.ranked_ids
                or scores != self.model.scores
            ):
                self.model.filters = filters
                self.model.ranked_ids = ids
                self.model.scores = scores
                self.model.refresh()
            self.status.setText(
                f"{len(hits)} results (up to {limit}). "
                + (
                    "From photos indexed so far. Results update as indexing continues."
                    if query and updating
                    else (
                        "Ranked by cosine similarity; relevance estimates, not proof of contents."
                        if query
                        else "Metadata filters only; no model inference used."
                    )
                )
                + (f" Used CPU. {reason}" if reason else "")
            )

        job.signals.result.connect(ready)
        self.search_job = job
        self.track(job, live=live)

    def refine_results(self) -> None:
        """Rerank the fast shortlist with a verified local ViT-L/14 checkpoint."""
        query, filters, ids = self.refinement_query, self.model.filters, self.model.ranked_ids
        if (
            not query
            or filters is None
            or not ids
            or self.jobs
            or self.closing
            or self.config.architecture not in {"ViT-B-16", "ViT-B-32"}
        ):
            return
        manager = CheckpointManager(self.service.assets.parent / "models", CLIP_VIT_L14)
        allow_download = False
        if not manager.path.is_file():
            allow_download = (
                QMessageBox.question(
                    self,
                    "Download search refinement model?",
                    f"Download ViT-L/14 ({CLIP_VIT_L14.size / 1024**2:.0f} MiB) for local refinement?\n\n"
                    f"The model card declares MIT. Review its license and usage limitations: {CLIP_VIT_L14.license_url}",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel,
                )
                == QMessageBox.StandardButton.Yes
            )
            if not allow_download:
                return
        config = self.config
        self.status.setText("Preparing local search refinement…")

        def execute(
            cancel: threading.Event, progress: Callable[[str], None]
        ) -> tuple[list[SearchHit], str] | None:
            """Load the secondary model and score only the bounded, filtered shortlist."""

            def report(update: DownloadProgress) -> None:
                """Report installation progress without blocking the UI."""
                progress(
                    f"ViT-L/14 · {update.stage}"
                    + (f" ({update.received / update.total:.0%})" if update.total else "")
                )

            try:
                checkpoint = (
                    manager.install(cancel, report, license_accepted=True)
                    if allow_download
                    else manager.inspect(cancel)
                )
                if checkpoint is None:
                    raise ValueError(
                        "Repair the ViT-L/14 model in Search & tag settings before refining results."
                    )
                secondary = replace(
                    config,
                    architecture=CLIP_VIT_L14.architecture,
                    checkpoint=str(checkpoint),
                    license_accepted=True,
                    license_note=f"MIT; {CLIP_VIT_L14.license_url}",
                )
                with self.service.inference_lock:
                    check_cancel(cancel)
                    self.provider_result = None
                    self.provider_key = ()
                    provider, reason = self.get_provider(secondary, cancel)
                return (
                    self.service.rerank(
                        provider, query, filters, ids[:REFINEMENT_LIMIT], cancel, progress
                    ),
                    reason,
                )
            except CancelledError:
                return None

        job = Job(execute)

        def ready(result: tuple[list[SearchHit], str] | None) -> None:
            """Keep unrefined hits accessible and publish only secondary scores for reranked hits."""
            if result is None or job.cancel.is_set() or self.closing:
                return
            hits, reason = result
            self.refinement_query = ""
            if hits:
                scores = {hit.photo_id: hit.score for hit in hits}
                self.model.ranked_ids = (
                    *scores,
                    *(photo_id for photo_id in ids if photo_id not in scores),
                )
                self.model.scores = scores
                self.model.refresh()
                status = f"Refined {len(hits)} of {len(ids)} results with ViT-L/14. Remaining results keep their original order."
            else:
                status = "No results could be refined. The original ranking is still available."
            self.status.setText(status + (f" Used CPU. {reason}" if reason else ""))

        def show_progress(message: str) -> None:
            """Keep refinement progress visible while its worker remains active."""
            if not job.cancel.is_set() and not self.closing:
                self.status.setText(message)

        job.signals.progress.connect(show_progress)
        job.signals.result.connect(ready)
        self.search_job = job
        self.track(job)

    def cancel(self, resume: bool = False) -> None:
        """Request cancellation after the current non-interruptible operation."""
        self.pending_index = False
        if self.search_job is not None or self.live_query is not None:
            self.live_query = None
            self.live_timer.stop()
            if self.search_job is not None:
                self.cancel_job(self.search_job, resume)
            if not self.closing:
                self.status.setText("Search cancelled.")
        elif self.running is not None:
            self.cancel_job(self.running, resume)
            self.status.setText("Cancelling after the current inference…")

    def cancel_job(self, job: Job, resume: bool) -> None:
        """Signal cancellation without overriding an earlier explicit cancellation."""
        if not job.cancel.is_set():
            job.cancel.resume_on_restart = resume
            job.cancel.set()

    def shutdown(self) -> None:
        """Stop new work and preserve unfinished local indexing for restart."""
        self.closing = True
        self.cancel(resume=True)
        if self.index_job is not None:
            self.cancel_job(self.index_job, resume=True)
