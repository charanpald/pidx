"""Provide main window operations for the local photo catalog."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from importlib.resources import files
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QSettings, Qt, QThreadPool, QTimer
from PySide6.QtGui import QAction, QColor, QKeySequence, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from focal import __version__
from focal.ai.faces import FaceService, PersonNameMatch
from focal.ai.semantic_search import SemanticService
from focal.core.cache import ThumbnailCache
from focal.core.job_journal import JobJournal
from focal.core.jobs import Job
from focal.core.monitor import LibraryMonitor
from focal.core.scanner import ScanProgress, scan
from focal.core.search import SearchFilters
from focal.core.settings import AppConfig
from focal.core.thumbnails import ensure_cache
from focal.database.store import BackgroundJob, Store
from focal.services.captions import CaptionService
from focal.services.library import LibraryService
from focal.services.ocr import OCRService
from focal.services.tags import TagService
from focal.services.transcripts import TranscriptService
from focal.ui.accessibility import label_controls, shortcut_text
from focal.ui.autotags_view import AutotagsView
from focal.ui.caption_dialog import CaptionDialog
from focal.ui.collections_view import CollectionsView
from focal.ui.explore_view import ExploreView
from focal.ui.icons import ui_icon
from focal.ui.index_progress import IndexProgress
from focal.ui.library_statistics import LibraryStatisticsDialog
from focal.ui.ocr_dialog import OCRDialog
from focal.ui.people_view import PeopleView
from focal.ui.photo_grid import PhotoGrid, PhotoModel
from focal.ui.photo_viewer import PhotoViewer
from focal.ui.places_view import PlacesView
from focal.ui.search_view import SearchView
from focal.ui.settings_view import SettingsDialog
from focal.ui.timeline_view import TimelineView
from focal.ui.transcripts import TranscriptDialog


class MainWindow(QMainWindow):
    """Coordinate catalog navigation, background work, and safe application shutdown."""

    def __init__(
        self,
        store: Store,
        cache: Path,
        config: AppConfig | None = None,
        default_cache: Path | None = None,
    ) -> None:
        """Assemble native views and coordinate injected catalog storage and worker pools."""
        super().__init__()
        self.store, self.cache = store, cache
        self.caption_service = CaptionService(store)
        self.caption_dialog: CaptionDialog | None = None
        self.ocr_service = OCRService(store)
        self.ocr_dialog: OCRDialog | None = None
        self.transcript_service = TranscriptService(store)
        self.transcript_dialog: TranscriptDialog | None = None
        self.default_cache = default_cache or cache
        self.config = config or AppConfig()
        self.journal = JobJournal(store)
        self.closing = self.maintenance_mode = False
        self.extra_section = ""
        self.pending_folders: dict[str, bool] = {}
        self.cancelled_folders: set[str] = set()
        self.cache_trim_pending = False
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(4)
        self.scan_pool = QThreadPool(self)
        self.scan_pool.setMaxThreadCount(1)
        self.jobs: set[Job] = set()
        self.tasks: set[Job] = set()
        self.active_folders: set[str] = set()
        self.folder_scans: dict[str, Job] = {}
        self.monitor_request = 0
        self.viewer_pool = QThreadPool(self)
        self.viewer_pool.setMaxThreadCount(1)
        self.showing_people = False
        self.showing_search = False
        # Retain pre-rebrand preference keys so theme and thumbnail choices survive.
        self.settings = QSettings("focal", "focal")
        self.ai_paused = self.settings.value("ai_index_paused", False, type=bool) is True
        self.ai_recovering = True
        self.ai_startup_ready = False
        self.ai_scan_pending = False
        self.ai_resume_generation = 0
        self.setWindowTitle("pidx · Your photos, at home")
        self.resize(1240, 820)
        self.setAcceptDrops(True)
        self.pages = QStackedWidget()
        self.setCentralWidget(self.pages)
        self.library_page = QWidget()
        self.pages.addWidget(self.library_page)
        self.viewer: PhotoViewer | None = None
        self.retired_viewers: set[PhotoViewer] = set()
        self.gallery_focus: QWidget | None = None
        self.gallery_fullscreen = False
        layout = QHBoxLayout(self.library_page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.sidebar_panel = QWidget()
        self.sidebar_panel.setObjectName("librarySidebar")
        self.sidebar_panel.setFixedWidth(216)
        sidebar_layout = QVBoxLayout(self.sidebar_panel)
        sidebar_layout.setContentsMargins(12, 16, 12, 14)
        sidebar_layout.setSpacing(6)
        brand_layout = QHBoxLayout()
        brand_layout.setContentsMargins(8, 2, 4, 12)
        brand_layout.setSpacing(10)
        brand_icon = QLabel()
        brand_icon.setPixmap(QApplication.windowIcon().pixmap(28, 28))
        brand_layout.addWidget(brand_icon)
        brand = QLabel("pidx")
        brand.setObjectName("libraryBrand")
        brand_layout.addWidget(brand, 1)
        sidebar_layout.addLayout(brand_layout)
        self.sidebar = QListWidget()
        self.sidebar.setObjectName("libraryNavigation")
        self.sidebar.setIconSize(QtCore.QSize(18, 18))
        self.sidebar.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._section_icons = {
            "All Photos": "photos",
            "Recently Added": "recent",
            "Favorites": "star",
            "Timeline": "timeline",
            "Videos": "video",
            "Documents": "document",
            "Albums": "folder",
            "People": "people",
            "Places": "places",
            "Search": "search",
            "Explore": "explore",
            "Autotags": "tags",
            "Duplicates": "copies",
            "Trash": "trash",
        }
        for name in self._section_icons:
            self.sidebar.addItem(name)
        sidebar_layout.addWidget(self.sidebar, 1)
        layout.addWidget(self.sidebar_panel)
        main_pane = QWidget()
        main_pane.setObjectName("libraryMain")
        content = QVBoxLayout(main_pane)
        content.setContentsMargins(24, 16, 24, 12)
        content.setSpacing(12)
        self.section_picker = QComboBox()
        self.section_picker.setAccessibleName("Library section")
        self.section_picker.setToolTip("Switch library section")
        self.section_picker.setIconSize(QtCore.QSize(18, 18))
        self.section_picker.addItems(list(self._section_icons))
        self.section_picker.textActivated.connect(self._select_section)
        content.addWidget(self.section_picker, alignment=Qt.AlignmentFlag.AlignLeft)
        self.pause_ai = QAction(self)
        self.pause_ai.triggered.connect(self.toggle_ai_indexing)
        self.gallery_header = QWidget()
        heading = QVBoxLayout(self.gallery_header)
        heading.setContentsMargins(2, 4, 2, 2)
        heading.setSpacing(2)
        self.gallery_title = QLabel("All Photos")
        self.gallery_title.setObjectName("galleryTitle")
        heading.addWidget(self.gallery_title)
        self.count_label = QLabel("0 photos")
        self.count_label.setObjectName("libraryCount")
        heading.addWidget(self.count_label)
        self.search_transcripts_button = QPushButton("Search transcripts…")
        self.search_transcripts_button.clicked.connect(lambda: self.open_transcripts())
        self.search_transcripts_button.hide()
        heading.addWidget(self.search_transcripts_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.ocr_button = QPushButton("Recognize text…")
        self.ocr_button.clicked.connect(lambda: self.open_ocr())
        self.ocr_button.hide()
        heading.addWidget(self.ocr_button, alignment=Qt.AlignmentFlag.AlignLeft)
        content.addWidget(self.gallery_header)
        self.person_back = QPushButton("People")
        self.person_back.setVisible(False)
        self.person_back.clicked.connect(self.show_people)
        content.addWidget(self.person_back)
        self.model = PhotoModel(store, self.pool)
        self.model.failure.connect(self.show_error)
        self.grid = PhotoGrid(self.model)
        self.grid.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.grid.customContextMenuRequested.connect(self.context_menu)
        self.empty = QWidget()
        self.empty.setObjectName("libraryEmpty")
        empty_layout = QVBoxLayout(self.empty)
        empty_layout.setContentsMargins(24, 24, 24, 24)
        empty_layout.setSpacing(12)
        empty_layout.addStretch()
        self.empty_icon = QLabel()
        self.empty_icon.setObjectName("libraryEmptyIcon")
        self.empty_icon.setFixedSize(60, 60)
        self.empty_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(self.empty_icon, alignment=Qt.AlignmentFlag.AlignHCenter)
        self.empty_title = QLabel("Add a folder to start your library")
        self.empty_title.setObjectName("libraryEmptyTitle")
        self.empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(self.empty_title)
        self.empty_hint = QLabel("Choose a folder or drop it here. Your originals stay in place.")
        self.empty_hint.setObjectName("libraryEmptyHint")
        self.empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_hint.setWordWrap(True)
        empty_layout.addWidget(self.empty_hint)
        self.empty_add = QPushButton("Add folder")
        self.empty_add.setObjectName("addFolder")
        self.empty_add.clicked.connect(self.choose_folder)
        empty_layout.addWidget(self.empty_add, alignment=Qt.AlignmentFlag.AlignHCenter)
        empty_layout.addStretch()
        content.addWidget(self.empty, 1)
        content.addWidget(self.grid, 1)
        self.face_service = FaceService(store)
        self.people_view = PeopleView(self.face_service, self)
        self.people_view.setVisible(False)
        self.people_view.browsePerson.connect(self.browse_person)
        self.people_view.openFacePhoto.connect(self.open_face_photo)
        self.people_view.changed.connect(self.refresh)
        content.addWidget(self.people_view, 1)
        self.search_view = SearchView(SemanticService(store), self.pool, self)
        self.search_view.setVisible(False)
        self.apply_ai_pause()
        content.addWidget(self.search_view, 1)
        self.collections = {
            name: CollectionsView(name, store, self.pool, self.viewer_pool, self)
            for name in ("Albums", "Duplicates", "Trash")
        }
        self.places_view = PlacesView(store, self.pool, self)
        self.timeline_view = TimelineView(store, self.pool, self)
        self.timeline_view.photoRequested.connect(self.show_photo)
        self.autotags_view = AutotagsView(TagService(store), self.pool, self)
        self.explore_view = ExploreView(
            store,
            self.pool,
            self.search_view.pool,
            self.search_view.rank_explore,
            self,
            live_worker=lambda: self.search_view.live_pool if self.search_view.index_job else None,
        )
        self.explore_view.settings_button.clicked.connect(self.search_view.settings)
        self.explore_view.index_button.clicked.connect(self.search_view.request_index)
        self.search_view.indexControlsChanged.connect(self.explore_view.update_index_controls)
        self.search_view.update_controls()
        self.explore_index_refresh = QTimer(self)
        self.explore_index_refresh.setSingleShot(True)
        self.explore_index_refresh.setInterval(3000)
        self.explore_index_refresh.timeout.connect(self.refresh_explore)
        self.search_view.indexingStarted.connect(self.autotags_view.track_indexing)
        self.search_view.indexingStarted.connect(self.track_explore_indexing)
        self.search_view.tagsChanged.connect(self.refresh_autotags)
        self.search_view.tagsChanged.connect(self.refresh_explore)
        self.search_view.configurationChanged.connect(self.refresh_explore)
        self.extra_views: dict[
            str, CollectionsView | PlacesView | TimelineView | AutotagsView | ExploreView
        ] = {
            **self.collections,
            "Places": self.places_view,
            "Timeline": self.timeline_view,
            "Autotags": self.autotags_view,
            "Explore": self.explore_view,
        }
        for view in self.extra_views.values():
            view.setVisible(False)
            content.addWidget(view, 1)
        for collection in self.collections.values():
            collection.changed.connect(self.library_changed)
        self.model.totalChanged.connect(self.update_count)
        self.face_progress = IndexProgress("Face indexing")
        self.object_progress = IndexProgress("Object indexing")
        self.people_view.indexingStarted.connect(self.face_progress.track)
        self.search_view.indexingStarted.connect(self.object_progress.track)
        content.addWidget(self.face_progress)
        content.addWidget(self.object_progress)
        self.progress = QProgressBar()
        self.progress.setObjectName("libraryScanProgress")
        self.progress.setVisible(False)
        self.progress.setMaximumHeight(6)
        self.progress.setTextVisible(False)
        content.addWidget(self.progress)
        bottom_bar = QWidget()
        bottom_bar.setObjectName("libraryStatusBar")
        bottom = QHBoxLayout(bottom_bar)
        bottom.setContentsMargins(0, 8, 0, 0)
        bottom.setSpacing(10)
        self.status = QLabel("Add a folder to start. Originals stay where they are.")
        self.status.setObjectName("libraryStatusText")
        bottom.addWidget(self.status, 1)
        self.cancel_button = QPushButton("Cancel indexing")
        self.cancel_button.setEnabled(False)
        self.cancel_button.setVisible(False)
        self.cancel_button.clicked.connect(self.cancel_jobs)
        bottom.addWidget(self.cancel_button)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(80, 256)
        slider.setValue(int(str(self.settings.value("thumbnail_size", 160))))
        slider.setMaximumWidth(140)
        slider.setToolTip("Thumbnail size")
        slider_label = QLabel("Thumbnail size")
        slider_label.setObjectName("libraryStatusText")
        bottom.addWidget(slider_label)
        for grid in [
            self.grid,
            self.search_view.grid,
            self.places_view.grid,
            self.autotags_view.grid,
            self.explore_view.grid,
            *(view.grid for view in self.collections.values()),
        ]:
            grid.activated.connect(self.open_photo)
            grid.resize_thumbnails(slider.value())
            slider.valueChanged.connect(grid.resize_thumbnails)
        self.timeline_view.resize_thumbnails(slider.value())
        slider.valueChanged.connect(self.timeline_view.resize_thumbnails)
        slider.valueChanged.connect(lambda value: self.settings.setValue("thumbnail_size", value))
        bottom.addWidget(slider)
        content.addWidget(bottom_bar)
        layout.addWidget(main_pane, 1)
        self.sidebar.currentTextChanged.connect(self.section)
        self._select_section("All Photos")
        self.apply_theme()
        QApplication.styleHints().colorSchemeChanged.connect(self.apply_theme)
        self.sidebar.setAccessibleName("Library sections")
        slider.setAccessibleName("Thumbnail size")
        self.grid.setAccessibleName("Photo library")
        self.progress.setAccessibleName("Indexing progress")
        file_menu = self.menuBar().addMenu("&File")
        view_menu = self.menuBar().addMenu("&View")
        help_menu = self.menuBar().addMenu("&Help")

        def action(
            menu: QtWidgets.QMenu, title: str, key: str, callback: Callable[[], object]
        ) -> None:
            """Add a named menu action with its keyboard shortcut and callback."""
            item = QAction(title, self)
            if key:
                item.setShortcut(QKeySequence(key))
            item.triggered.connect(callback)
            menu.addAction(item)

        action(file_menu, "Add &folder…", "Ctrl+O", self.choose_folder)
        action(file_menu, "&Rescan folders", "", self.rescan_folders)
        file_menu.addAction(self.pause_ai)
        action(file_menu, "&Library Statistics…", "", self.library_statistics_dialog)
        action(file_menu, "&Settings…", "Ctrl+,", self.settings_dialog)
        action(file_menu, "&Quit", "Ctrl+Q", self.close)
        self.sidebar_action = QAction("Show &sidebar", self)
        self.sidebar_action.setCheckable(True)
        self.sidebar_action.setShortcut(QKeySequence("F9"))
        view_menu.addAction(self.sidebar_action)
        visible = self.settings.value("sidebar_visible", False, type=bool) is True
        self.sidebar_action.setChecked(visible)
        self.set_sidebar_visible(visible, remember=False)
        self.sidebar_action.toggled.connect(self.set_sidebar_visible)
        action(view_menu, "Focus &search", "Ctrl+F", self.focus_search)
        action(view_menu, "All Photos", "Alt+1", lambda: self._select_section("All Photos"))
        action(view_menu, "People", "Alt+2", lambda: self._select_section("People"))
        action(view_menu, "Search", "Alt+3", lambda: self._select_section("Search"))
        action(
            help_menu,
            "&Keyboard shortcuts",
            "F1",
            lambda: QMessageBox.information(self, "Keyboard shortcuts", shortcut_text()),
        )
        action(
            help_menu,
            "&About pidx",
            "",
            lambda: QMessageBox.about(
                self,
                "About pidx",
                f"pidx {__version__}\nLocal, non-destructive photo management for Linux.\nMIT license. Location data © GeoNames (CC BY 4.0).\nOptional model weights have their own licenses.\nNo telemetry or cloud inference.",
            ),
        )
        label_controls(self)
        self.model.refresh()
        self.monitor = LibraryMonitor(self.pool, self)
        self.monitor.changed.connect(lambda folder: self.import_folder(Path(folder), saved=True))
        self.apply_config(self.config)
        startup = Job(lambda cancel, progress: self.journal.recover())
        startup.signals.result.connect(self.recover_startup_jobs)
        self.run_task(startup)
        self.import_refresh = QTimer(self)
        self.import_refresh.setSingleShot(True)
        self.import_refresh.setInterval(1500)
        self.import_refresh.timeout.connect(self.refresh_import_view)
        self.cache_timer = QTimer(self)
        self.cache_timer.setInterval(60000)
        self.cache_timer.timeout.connect(self.trim_cache)
        self.cache_timer.start()
        if self.config.monitoring:
            self.rescan_folders()

    def set_sidebar_visible(self, visible: bool, *, remember: bool = True) -> None:
        """Switch between navigation controls without changing the active library view."""
        had_navigation_focus = self.sidebar.hasFocus() or self.section_picker.hasFocus()
        self.sidebar_panel.setVisible(visible)
        self.section_picker.setVisible(not visible)
        if had_navigation_focus:
            (self.sidebar if visible else self.section_picker).setFocus()
        if remember:
            self.settings.setValue("sidebar_visible", visible)

    def focus_search(self) -> None:
        """Open the Search view and focus its concept input."""
        self._select_section("Search")
        self.search_view.query.setFocus()

    def _select_section(self, name: str) -> None:
        """Activate a section from either navigation control or a shortcut."""
        item = self.sidebar.findItems(name, Qt.MatchFlag.MatchExactly)[0]
        if item is self.sidebar.currentItem() and name == "People" and not self.showing_people:
            self.section(name)
        else:
            self.sidebar.setCurrentItem(item)

    def apply_config(self, config: AppConfig) -> None:
        """Apply saved worker, cache and People preferences before refreshing folder monitoring."""
        self.config = config
        self.people_view.set_show_ignored_groups(config.show_ignored_groups)
        self.pool.setMaxThreadCount(config.workers)
        self.scan_pool.setMaxThreadCount(config.scan_workers)
        self.cache = (
            Path(config.cache_path).expanduser().resolve()
            if config.cache_path
            else self.default_cache
        )
        self.configure_monitor()

    def configure_monitor(self) -> None:
        """Load saved roots and configure bounded watches outside maintenance or shutdown."""
        if self.closing or self.maintenance_mode:
            return
        self.monitor_request += 1
        request = self.monitor_request
        job = Job(lambda cancel, progress: self.store.folders())

        def ready(roots: list[str]) -> None:
            """Apply a completed worker result only to the current view generation."""
            if not self.closing and not self.maintenance_mode and request == self.monitor_request:
                self.monitor.configure(
                    roots,
                    self.config,
                    [self.cache, Path(str(self.store.engine.url.database)).parent],
                )

        job.signals.result.connect(ready)
        self.run_task(job)

    def apply_ai_pause(self) -> None:
        """Reflect the persistent pause setting in both indexing workers and the File menu."""
        self.people_view.set_index_paused(self.ai_paused)
        self.search_view.set_index_paused(self.ai_paused)
        self.pause_ai.setText("Resume AI indexing" if self.ai_paused else "Pause AI indexing")

    def toggle_ai_indexing(self) -> None:
        """Persist a user pause or resume both indexers from committed catalog work."""
        self.ai_paused = not self.ai_paused
        self.settings.setValue("ai_index_paused", self.ai_paused)
        self.ai_resume_generation += 1
        self.apply_ai_pause()
        if not self.ai_paused:
            self.ai_recovering = True
            self.resume_ai_indexing(self.ai_resume_generation)

    def resume_ai_indexing(self, generation: int) -> None:
        """Wait for paused jobs to release workers before reading their durable queue."""
        if generation != self.ai_resume_generation or self.closing or self.ai_paused:
            return
        if (
            not self.ai_startup_ready
            or self.people_view.running
            or self.search_view.index_job
            or self.maintenance_mode
        ):
            QTimer.singleShot(100, lambda: self.resume_ai_indexing(generation))
            return
        job = Job(lambda cancel, progress: self.journal.queued_ai())

        def ready(rows: list[BackgroundJob]) -> None:
            """Start deferred work only for the current resume request."""
            if generation == self.ai_resume_generation and not self.ai_paused:
                self.recover_jobs(rows, frozenset({"faces", "semantic_index"}), generation)

        job.signals.result.connect(ready)
        self.run_task(job)

    def request_ai_index(self) -> None:
        """Queue incremental inference after a successful scan when background work is enabled."""
        if self.ai_paused:
            return
        if self.ai_recovering:
            self.ai_scan_pending = True
            return
        self.people_view.start_index()
        self.search_view.request_index()

    def recover_startup_jobs(self, rows: list[BackgroundJob]) -> None:
        """Recover durable local work before starting any missing index passes."""
        self.ai_startup_ready = True
        self.recover_jobs(rows, frozenset({"faces", "semantic_index"}))

    def recover_jobs(
        self,
        rows: list[BackgroundJob],
        automatic: frozenset[str] | None = None,
        generation: int | None = None,
    ) -> None:
        """Dispatch recovered work in order, deferring AI work while paused."""
        if self.closing or (generation is not None and generation != self.ai_resume_generation):
            return
        if self.maintenance_mode:
            QTimer.singleShot(100, lambda: self.recover_jobs(rows, automatic, generation))
            return
        if generation is None and automatic is not None and self.ai_resume_generation:
            # A newer resume request owns AI recovery; still recover scans and duplicate work.
            automatic = None
            rows = [
                row
                for row in rows
                if row.kind not in {"faces", "semantic_index", "semantic_rebuild"}
            ]
        while (
            rows
            and self.ai_paused
            and rows[0].kind in {"faces", "semantic_index", "semantic_rebuild"}
        ):
            rows = rows[1:]
        if (
            self.people_view.jobs
            or self.search_view.jobs
            or not self.people_view.loaded_config
            or not self.search_view.loaded_config
            or self.collections["Duplicates"].running
        ):
            QTimer.singleShot(100, lambda: self.recover_jobs(rows, automatic, generation))
            return
        if not rows:
            if automatic is not None:
                self.ai_recovering = False
                if not self.ai_paused:
                    if self.ai_scan_pending or "faces" in automatic:
                        self.people_view.start_index()
                    if self.ai_scan_pending or "semantic_index" in automatic:
                        self.search_view.request_index()
                self.ai_scan_pending = False
            return
        row = rows[0]
        payload = json.loads(row.payload)
        if row.kind == "scan":
            self.import_folder(
                Path(row.key),
                row.id,
                saved=True,
                reimport_emptied=payload.get("reimport_emptied") is True,
            )
        elif row.kind == "duplicates":
            self.collections["Duplicates"].find_similar()
        elif (
            row.kind == "faces"
            and self.people_view.config.enabled
            and not self.people_view.dependencies_missing
        ):
            regroup = payload.get("regroup", False)
            self.people_view.start_index(regroup)
            if not regroup and automatic is not None:
                automatic = automatic - {"faces"}
        elif (
            row.kind.startswith("semantic")
            and self.search_view.config.enabled
            and not self.search_view.missing
        ):
            if row.kind == "semantic_rebuild":
                self.search_view.rebuild()
            else:
                self.search_view.request_index()
                if automatic is not None:
                    automatic = automatic - {"semantic_index"}
        else:

            def cancel_unavailable(
                cancel: threading.Event, progress: Callable[[str], None], job_id: str = row.id
            ) -> None:
                """Retain a terminal explanation when recovered work lacks an enabled model."""
                self.journal.update(
                    job_id,
                    state="cancelled",
                    message="Enable a compatible local model before retrying",
                )

            job = Job(cancel_unavailable)
            self.run_task(job)
        QTimer.singleShot(100, lambda: self.recover_jobs(rows[1:], automatic, generation))

    def set_maintenance(self, active: bool) -> None:
        """Suspend folder monitoring during catalog maintenance."""
        self.maintenance_mode = active
        if active:
            self.monitor.stop()
        else:
            self.configure_monitor()

    def busy(self) -> bool:
        """Report whether worker references or thread pools still contain active local work."""
        return bool(
            self.jobs
            or self.tasks
            or self.people_view.jobs
            or self.search_view.jobs
            or any(view.jobs for view in self.extra_views.values())
            or self.pool.activeThreadCount()
            or self.viewer_pool.activeThreadCount()
            or self.retired_viewers
        )

    def library_statistics_dialog(self) -> None:
        """Open a fresh statistics snapshot and load it on the general worker pool."""
        if self.closing or self.maintenance_mode:
            return
        dialog = LibraryStatisticsDialog(self)
        library = LibraryService(self.store)
        job = Job(lambda _cancel, _progress: library.statistics())
        job.signals.result.connect(dialog.show_statistics)
        self.run_task(job, on_error=dialog.show_error)
        dialog.open()

    def settings_dialog(self) -> None:
        """Open advanced settings and apply accepted changes or a staged restore restart."""
        theme = str(self.settings.value("theme", "System"))
        dialog = SettingsDialog(
            self.store,
            self.cache,
            self.busy,
            self.set_maintenance,
            self,
            theme=theme,
        )

        def semantic_settings() -> None:
            """Open paired-encoder setup only after semantic work has settled."""
            if self.search_view.loaded_config and not self.search_view.jobs:
                self.search_view.settings(parent=dialog)
            else:
                QMessageBox.information(
                    dialog,
                    "Search is busy",
                    "Wait for search work to finish or cancel it before changing models.",
                )

        def refresh_face_model() -> None:
            """Refresh the table after a saved face model change."""
            dialog.set_face_model(self.people_view.config)

        def refresh_semantic_model() -> None:
            """Refresh the table after a saved search model change."""
            dialog.set_semantic_model(self.search_view.config)

        dialog.folderRemoved.connect(self.folder_removed)
        dialog.faceSettingsRequested.connect(lambda: self.people_view.settings(dialog))
        dialog.findFacesRequested.connect(self.people_view.start_index)
        dialog.regroupFacesRequested.connect(lambda: self.people_view.start_index(regroup=True))
        dialog.cancelFacesRequested.connect(self.people_view.cancel)
        self.people_view.jobControlsChanged.connect(dialog.update_face_job_controls)
        self.people_view.statusChanged.connect(dialog.face_status.setText)
        dialog.update_face_job_controls(*self.people_view.job_controls())
        dialog.face_status.setText(self.people_view.status.text())
        dialog.semanticSettingsRequested.connect(semantic_settings)
        self.people_view.changed.connect(refresh_face_model)
        self.search_view.configurationChanged.connect(refresh_semantic_model)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        self.people_view.changed.disconnect(refresh_face_model)
        self.search_view.configurationChanged.disconnect(refresh_semantic_model)
        if dialog.restart:
            app = QApplication.instance()
            assert app is not None
            app.setProperty("restartRequested", True)
            self.close()
        else:
            self.set_maintenance(False)
            if accepted:
                selected_theme = dialog.theme.currentText()
                if selected_theme != theme:
                    self.settings.setValue("theme", selected_theme)
                    self.apply_theme()
                old_cache = self.cache
                self.apply_config(dialog.config)
                for folder in dialog.added_folders:
                    self.add_photo_folder(Path(folder))
                if old_cache != self.cache:
                    self.rescan_folders()
                self.trim_cache()
                if dialog.retry_row:
                    self.recover_jobs([dialog.retry_row])
            self.library_changed()
            if dialog.photos_cleared and self.showing_people:
                self.people_view.reload()
        dialog.deleteLater()

    def library_changed(self) -> None:
        """Refresh visible catalog views after authoritative organization changes."""
        if self.closing:
            return
        self.refresh()
        if self.extra_section:
            self.extra_views[self.extra_section].reload()
        self.search_view.model.refresh()

    def track_explore_indexing(self, job: Job) -> None:
        """Connect shared semantic progress to scheduled Explore ranking refreshes."""
        job.signals.indexing.connect(self.queue_explore_refresh)

    def queue_explore_refresh(self, phase: str, checked: int, total: int) -> None:
        """Coalesce progress into periodic refreshes of the open semantic gallery."""
        if (
            checked
            and (self.extra_section == "Explore" or self.browsing_documents())
            and not self.explore_index_refresh.isActive()
        ):
            self.explore_index_refresh.start()

    def refresh_explore(self) -> None:
        """Refresh Explore or Documents after semantic settings or indexing change."""
        self.explore_index_refresh.stop()
        if self.closing or self.maintenance_mode:
            return
        if self.extra_section == "Explore":
            self.explore_view.reload()
        elif self.browsing_documents():
            self.refresh()

    def browsing_documents(self) -> bool:
        """Report whether Documents owns the active library grid."""
        return (
            not self.extra_section
            and not self.showing_people
            and not self.showing_search
            and self.gallery_title.text() == "Documents"
        )

    def refresh_autotags(self) -> None:
        """Refresh the open automatic-tag view after semantic indexing commits changes."""
        if self.extra_section == "Autotags" and not self.closing and not self.maintenance_mode:
            self.autotags_view.reload()

    def trim_cache(self) -> None:
        """Queue bounded managed-thumbnail eviction after checking for existing maintenance work."""
        if self.closing or self.maintenance_mode or self.cache_trim_pending:
            return
        self.cache_trim_pending = True
        cache, limit = self.cache, self.config.cache_mb * 1024**2
        job = Job(lambda cancel, progress: ThumbnailCache(self.store, cache).trim(limit))
        job.signals.finished.connect(lambda: setattr(self, "cache_trim_pending", False))
        self.run_task(job)

    def apply_theme(self) -> None:
        """Apply the saved light or dark override, falling back to the desktop color scheme."""
        theme = self.settings.value("theme", "System")
        dark = theme == "Dark" or (
            theme != "Light" and QApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
        )
        palette = QApplication.style().standardPalette()
        for role, light, night in (
            (QPalette.ColorRole.Window, "#f7f7f5", "#141615"),
            (QPalette.ColorRole.Base, "#ffffff", "#1b1e1c"),
            (QPalette.ColorRole.Button, "#ffffff", "#232825"),
            (QPalette.ColorRole.Text, "#1c211e", "#eef2ee"),
            (QPalette.ColorRole.PlaceholderText, "#647068", "#9aa69e"),
            (QPalette.ColorRole.WindowText, "#1c211e", "#eef2ee"),
            (QPalette.ColorRole.ButtonText, "#1c211e", "#eef2ee"),
            (QPalette.ColorRole.Mid, "#e2e5e0", "#2f3632"),
            (QPalette.ColorRole.AlternateBase, "#eff2ee", "#252c28"),
            (QPalette.ColorRole.Link, "#235c42", "#7fc49d"),
            (QPalette.ColorRole.Highlight, "#235c42", "#2f6e50"),
            (QPalette.ColorRole.HighlightedText, "#ffffff", "#ffffff"),
        ):
            palette.setColor(role, QColor(night if dark else light))
        for role in (
            QPalette.ColorRole.Text,
            QPalette.ColorRole.WindowText,
            QPalette.ColorRole.ButtonText,
        ):
            palette.setColor(
                QPalette.ColorGroup.Disabled, role, QColor("#6e7871" if dark else "#8c968f")
            )
        QApplication.setPalette(palette)
        viewer_bar = "#181c1a" if dark else "#f2f3f0"
        arrow_suffix = "-dark" if dark else ""
        up_arrow = Path(str(files("focal").joinpath(f"resources/spin-up{arrow_suffix}.svg")))
        down_arrow = Path(str(files("focal").joinpath(f"resources/spin-down{arrow_suffix}.svg")))
        self.setStyleSheet(f"""
            QMenuBar {{
                background: palette(window);
                border-bottom: 1px solid palette(mid);
                padding: 2px 6px;
            }}
            QMenuBar::item {{ padding: 4px 8px; border-radius: 5px; }}
            QMenuBar::item:selected {{ background: palette(alternate-base); }}
            QWidget#librarySidebar {{
                background: palette(base);
                border-right: 1px solid palette(mid);
            }}
            QWidget#libraryEmpty {{
                background: palette(base);
                border: 1px solid palette(mid);
                border-radius: 14px;
            }}
            QLabel#libraryBrand {{ font-size: 22px; font-weight: 700; letter-spacing: -0.3px; }}
            QListWidget#libraryNavigation {{
                background: transparent; border: 0; outline: 0;
            }}
            QListWidget#libraryNavigation::item {{
                padding: 7px 10px; margin: 1px 0; border-radius: 7px; font-size: 13px;
                border: 1px solid transparent;
            }}
            QListWidget#libraryNavigation::item:hover {{ background: palette(alternate-base); }}
            QListWidget#libraryNavigation::item:selected {{
                background: palette(highlight); color: palette(highlighted-text); font-weight: 600;
            }}
            QListWidget#libraryNavigation:focus {{ border: 0; }}
            QListWidget#libraryNavigation::item:selected:focus {{
                border: 1px solid palette(highlighted-text);
            }}
            QPushButton {{
                min-height: 20px;
                padding: 6px 11px;
                border: 1px solid palette(mid);
                border-radius: 7px;
                background: palette(button);
                font-size: 13px;
            }}
            QPushButton:hover:enabled {{ background: palette(alternate-base); }}
            QPushButton:pressed:enabled {{ background: palette(mid); }}
            QPushButton:disabled {{ color: palette(placeholder-text); }}
            QPushButton#addFolder:enabled, QPushButton[active="true"]:enabled {{
                background: palette(highlight); color: palette(highlighted-text);
                border-color: palette(highlight); font-weight: 600;
            }}
            QPushButton#addFolder:hover:enabled, QPushButton[active="true"]:hover:enabled {{
                border-color: palette(link);
            }}
            QPushButton:focus {{ border-color: palette(highlight); }}
            QPushButton#addFolder:focus:enabled {{ border-color: palette(highlighted-text); }}
            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
                min-height: 20px;
                padding: 5px 9px;
                border: 1px solid palette(mid);
                border-radius: 7px;
                background: palette(base);
                font-size: 13px;
            }}
            QSpinBox, QDoubleSpinBox {{ padding-right: 26px; }}
            QLineEdit#searchQuery {{
                min-height: 24px;
                padding: 7px 12px;
                border-radius: 9px;
                font-size: 14px;
            }}
            QComboBox::drop-down {{ width: 24px; border: 0; }}
            QSpinBox::up-button, QDoubleSpinBox::up-button,
            QSpinBox::down-button, QDoubleSpinBox::down-button {{
                width: 20px;
                background: transparent;
                border-left: 1px solid palette(mid);
                subcontrol-origin: border;
            }}
            QSpinBox::up-button, QDoubleSpinBox::up-button {{ subcontrol-position: top right; }}
            QSpinBox::down-button, QDoubleSpinBox::down-button {{ subcontrol-position: bottom right; }}
            QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
                image: url("{up_arrow.as_posix()}"); width: 8px; height: 8px;
            }}
            QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
                image: url("{down_arrow.as_posix()}"); width: 8px; height: 8px;
            }}
            QSpinBox::up-button, QDoubleSpinBox::up-button {{
                border-top-right-radius: 6px;
            }}
            QSpinBox::down-button, QDoubleSpinBox::down-button {{
                border-bottom-right-radius: 6px;
            }}
            QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
            QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
                background: palette(alternate-base);
            }}
            QCheckBox, QRadioButton {{ spacing: 8px; }}
            QMenu {{
                background: palette(base);
                border: 1px solid palette(mid);
                border-radius: 8px;
                padding: 5px;
            }}
            QMenu::item {{ padding: 6px 28px 6px 22px; border-radius: 5px; }}
            QMenu::item:selected {{
                background: palette(highlight); color: palette(highlighted-text);
            }}
            QMenu::separator {{ height: 1px; background: palette(mid); margin: 5px 8px; }}
            QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
                border-color: palette(highlight);
            }}
            QLabel#galleryTitle {{ font-size: 28px; font-weight: 700; letter-spacing: -0.4px; }}
            QLabel[role="pageHeading"] {{
                font-size: 24px; font-weight: 700; padding: 2px 0 6px 0;
            }}
            QLabel[role="sectionHeading"] {{
                font-size: 15px; font-weight: 600; padding: 10px 4px 4px 4px;
            }}
            QLabel[role="mutedText"], QLabel#libraryCount, QLabel#libraryEmptyHint,
            QLabel#libraryStatusText, QLabel#viewerFaceStatus, QLabel#tagReviewHint {{
                color: palette(placeholder-text);
                font-size: 12px;
            }}
            QLabel#libraryEmptyTitle {{ font-size: 20px; font-weight: 700; }}
            QLabel#libraryEmptyIcon {{ background: palette(alternate-base); border-radius: 14px; }}
            QWidget#libraryStatusBar {{ border-top: 1px solid palette(mid); }}
            QWidget#viewerToolbar {{
                background: {viewer_bar};
                border-bottom: 1px solid palette(mid);
            }}
            QLabel#viewerFaceStatus {{
                background: {viewer_bar};
                border-top: 1px solid palette(mid);
            }}
            QListView#photoGallery {{ background: palette(window); }}
            QListView {{ border: 0; }}
            QListWidget#peopleGallery, QListWidget#faceGallery {{
                background: transparent; border: 0; padding: 4px;
            }}
            QListWidget#peopleGallery::item, QListWidget#faceGallery::item {{
                margin: 3px; padding: 6px; border: 1px solid transparent; border-radius: 9px;
            }}
            QListWidget#peopleGallery::item:hover, QListWidget#faceGallery::item:hover {{
                background: palette(alternate-base);
            }}
            QListWidget#peopleGallery::item:selected, QListWidget#faceGallery::item:selected {{
                background: palette(alternate-base); color: palette(text);
                border-color: palette(highlight);
            }}
            QListWidget, QTreeWidget {{
                background: palette(base);
                border: 1px solid palette(mid);
                border-radius: 8px;
                padding: 4px;
            }}
            QListWidget::item, QTreeWidget::item {{
                padding: 5px 6px;
                border-radius: 5px;
            }}
            QListWidget::item:hover, QTreeWidget::item:hover {{
                background: palette(alternate-base);
            }}
            QListWidget::item:selected, QTreeWidget::item:selected {{
                background: palette(highlight);
                color: palette(highlighted-text);
            }}
            QListWidget:focus, QTreeWidget:focus {{ border-color: palette(highlight); }}
            QProgressBar {{
                border: 1px solid palette(mid);
                border-radius: 5px;
                background: palette(base);
                text-align: center;
                max-height: 14px;
                font-size: 11px;
            }}
            QProgressBar::chunk {{ background: palette(highlight); border-radius: 4px; }}
            QProgressBar#libraryScanProgress {{
                border: 0; background: palette(alternate-base); max-height: 6px;
            }}
            QProgressBar#libraryScanProgress::chunk {{ border-radius: 3px; }}
            QSlider::groove:horizontal {{
                height: 4px;
                border-radius: 2px;
                background: palette(mid);
            }}
            QSlider::sub-page:horizontal {{
                height: 4px;
                border-radius: 2px;
                background: palette(highlight);
            }}
            QSlider::handle:horizontal {{
                width: 14px;
                height: 14px;
                margin: -5px 0;
                border-radius: 7px;
                border: 1px solid palette(mid);
                background: palette(base);
            }}
            QSlider::handle:horizontal:hover {{ border-color: palette(highlight); }}
            QScrollBar:vertical {{
                background: transparent;
                width: 10px;
                margin: 2px;
            }}
            QScrollBar::handle:vertical {{
                background: palette(mid);
                border-radius: 4px;
                min-height: 28px;
            }}
            QScrollBar::handle:vertical:hover {{ background: palette(placeholder-text); }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
            QSplitter::handle {{ background: palette(mid); width: 1px; height: 1px; }}
            """)
        for row, glyph in enumerate(self._section_icons.values()):
            icon = ui_icon(glyph, palette)
            self.sidebar.item(row).setIcon(icon)
            self.section_picker.setItemIcon(row, icon)
        self.empty_add.setIcon(ui_icon("add", palette, accent=True))
        self.empty_icon.setPixmap(ui_icon("photos", palette).pixmap(QtCore.QSize(34, 34)))
        self.person_back.setIcon(ui_icon("back", palette))

    def show_people(self) -> None:
        """Show identity review while hiding incompatible photo and search views."""
        self.extra_section = ""
        for view in self.extra_views.values():
            view.setVisible(False)
        self.showing_search = False
        self.search_view.setVisible(False)
        self.showing_people = True
        self.people_view.setVisible(True)
        self.gallery_header.hide()
        self.grid.setVisible(False)
        self.empty.setVisible(False)
        self.person_back.setVisible(False)
        self.people_view.reload()

    def browse_person(self, person_id: int, name: str) -> None:
        """Show photos assigned to the selected current supported identity."""
        self.showing_people = False
        self.people_view.setVisible(False)
        self.grid.setVisible(True)
        self.gallery_title.setText(name)
        self.gallery_header.show()
        self.person_back.setText("People")
        self.person_back.setVisible(True)
        self.model.sort_key = "capture"
        self.model.person_id = person_id
        self.model.filters = None
        self.model.favorites = False
        self.refresh()

    def section(self, name: str) -> None:
        """Activate the requested library view and keep the compact picker in sync."""
        self.section_picker.setCurrentText(name)
        self.extra_section = name if name in self.extra_views else ""
        self.search_transcripts_button.setVisible(name == "Videos")
        self.ocr_button.setVisible(name == "Documents")
        self.gallery_header.setVisible(not self.extra_section and name not in ("People", "Search"))
        for key, view in self.extra_views.items():
            view.setVisible(key == name)
        if self.extra_section:
            self.showing_search = self.showing_people = False
            for widget in (
                self.grid,
                self.empty,
                self.people_view,
                self.search_view,
                self.person_back,
            ):
                widget.setVisible(False)
            self.extra_views[name].reload()
            return
        if name == "Search":
            self.showing_search, self.showing_people = True, False
            self.people_view.setVisible(False)
            self.grid.setVisible(False)
            self.empty.setVisible(False)
            self.person_back.setVisible(False)
            self.search_view.setVisible(True)
            return
        self.showing_search = False
        self.search_view.setVisible(False)
        if name == "People":
            self.show_people()
            return
        self.showing_people = False
        self.people_view.setVisible(False)
        self.grid.setVisible(True)
        self.person_back.setVisible(False)
        self.model.person_id = None
        self.gallery_title.setText(name)
        self.model.favorites = name == "Favorites"
        self.model.filters = (
            SearchFilters(videos_only=True)
            if name == "Videos"
            else SearchFilters(documents_only=True) if name == "Documents" else None
        )
        self.model.sort_key = "imported" if name == "Recently Added" else "capture"
        self.refresh()

    def refresh(self) -> None:
        """Refresh the current filtered catalog view asynchronously."""
        if self.closing:
            return
        self.model.refresh()

    def choose_folder(self) -> None:
        """Prompt for a local photo directory and queue a non-destructive import."""
        folder = QFileDialog.getExistingDirectory(self, "Add photo folder")
        if folder:
            self.add_photo_folder(Path(folder))

    def add_photo_folder(self, folder: Path) -> None:
        """Open All Photos so a user-initiated import is visible as it indexes."""
        if self.closing or self.maintenance_mode:
            return
        self.return_to_gallery()
        self._select_section("All Photos")
        self.import_folder(folder, reimport_emptied=True)

    def run_task(self, job: Job, *, on_error: Callable[[str], None] | None = None) -> None:
        """Retain a general worker until its completion signal releases UI references."""
        self.tasks.add(job)
        job.signals.error.connect(on_error if on_error is not None else self.show_error)
        job.signals.finished.connect(lambda: self.tasks.discard(job))
        self.pool.start(job)

    def update_count(self, total: int) -> None:
        """Display the current section count and appropriate empty-library guidance."""
        if total and self.status.text().startswith("Add a folder to start"):
            self.status.setText("Library ready. Original files stay where they are.")
        if self.extra_section:
            self.empty.setVisible(False)
            return
        title = self.gallery_title.text()
        label = {"Videos": "video", "Documents": "document", "All Photos": "item"}.get(
            title, "photo"
        )
        self.count_label.setText(f"{total:,} {label}{'' if total == 1 else 's'}")
        browsing = not self.showing_people and not self.showing_search
        self.empty.setVisible(browsing and total == 0)
        self.grid.setVisible(browsing and total > 0)
        self.empty_title.setText(
            "No favorite photos yet"
            if self.model.favorites
            else (
                "No photos for this person"
                if self.model.person_id is not None
                else (
                    "No recently added photos"
                    if self.model.sort_key == "imported"
                    else "Add a folder to start your library"
                )
            )
        )
        can_import = not self.model.favorites and self.model.person_id is None
        self.empty_add.setVisible(can_import)
        self.empty_hint.setVisible(self.model.person_id is None)
        self.empty_hint.setText(
            "Restore photos from Trash, or add their folder again to re-import photos after emptying Trash."
            if can_import
            else "Mark a photo as a favorite to find it here."
        )
        if title == "Videos":
            self.empty_title.setText("No videos yet")
            self.empty_hint.setText(
                "Add a folder with supported videos. Video indexing uses FFmpeg and ffprobe."
            )
        elif title == "Documents":
            self.empty_title.setText("No documents yet")
            self.empty_hint.setText(
                "Right-click images to mark them as documents, or enable local semantic indexing "
                "in Search & tag settings to find likely documents automatically."
            )
            self.empty_add.hide()

    def rescan_folders(self) -> None:
        """Load saved roots asynchronously and queue incremental reconciliation scans."""
        job = Job(lambda cancel, progress: self.store.folders())

        def ready(folders: list[str]) -> None:
            """Apply a completed worker result only to the current view generation."""
            if not folders:
                self.status.setText("No library folders yet. Use Add folder to import photos.")
            for folder in folders:
                self.import_folder(Path(folder), saved=True)

        job.signals.result.connect(ready)
        self.run_task(job)

    def refresh_import_view(self) -> None:
        """Refresh the active sidebar view from committed photos, coalescing scan updates."""
        if not self.jobs or self.closing or self.maintenance_mode:
            return
        if self.viewer is not None:
            self.import_refresh.start()
            return
        if self.extra_section == "Explore":
            # Update visibility for ranked photos without showing unclassified imports.
            model = self.explore_view.model
        elif self.extra_section:
            view = self.extra_views[self.extra_section]
            if view.jobs:
                self.import_refresh.start()
            elif view is self.autotags_view:
                self.autotags_view.reload(live=True)
            else:
                view.reload()
            return
        elif self.showing_people:
            if self.people_view.jobs:
                self.import_refresh.start()
            else:
                self.people_view.reload(live=True)
            return
        else:
            model = self.search_view.model if self.showing_search else self.model
        if model.fetching:
            self.import_refresh.start()
        else:
            model.refresh()

    def scan_progress(self, detail: ScanProgress) -> None:
        """Display discovered, checked, indexed, and failed file counters."""
        if not isValid(self.progress) or not isValid(self.status):
            return
        self.progress.setVisible(True)
        if detail.phase == "Discovering":
            self.progress.setRange(0, 0)
            self.status.setText(f"Discovering files… {detail.total:,} found")
        else:
            self.progress.setRange(0, max(detail.total, 1))
            self.progress.setValue(detail.completed)
            self.status.setText(
                f"{detail.completed:,}/{detail.total:,} checked · "
                f"{detail.indexed:,} indexed · {detail.errors} errors · {detail.current}"
            )

    def folder_removed(self, path: str, roots_remain: bool) -> None:
        """Cancel work for a removed root and pause AI indexing after the last removal."""
        if path in self.active_folders:
            self.cancelled_folders.add(path)
        self.pending_folders.pop(path, None)
        if (job := self.folder_scans.get(path)) is not None:
            job.cancel.resume_on_restart = False
            job.cancel.set()
        self.monitor.stop()
        self.configure_monitor()
        if not roots_remain and not self.ai_paused:
            self.toggle_ai_indexing()

    def import_folder(
        self,
        folder: Path,
        job_id: str | None = None,
        *,
        saved: bool = False,
        reimport_emptied: bool = False,
    ) -> None:
        """Persist and deduplicate a root scan before beginning background discovery."""
        if self.closing or self.maintenance_mode:
            return
        register = not saved and job_id is None
        key = str(folder.expanduser().resolve()) if not saved else str(folder)
        if key in self.active_folders:
            self.pending_folders[key] = reimport_emptied or self.pending_folders.get(key, False)
            return
        self.active_folders.add(key)
        self.cancelled_folders.discard(key)

        def enqueue(cancel: threading.Event, progress: Callable[[str], None]) -> str:
            """Persist a local scan request before starting expensive filesystem work."""
            ensure_cache(self.cache, adopt_legacy=not self.config.cache_path)
            if register:
                if not Path(key).is_dir():
                    raise ValueError("Import requires a directory")
                data = Path(str(self.store.engine.url.database)).resolve().parent
                if Path(key) in {self.cache.resolve(), data}:
                    raise ValueError("Choose a photo directory, not pidx's data or cache directory")
            payload = {"reimport_emptied": True} if reimport_emptied else {}
            return job_id or self.journal.enqueue("scan", key, payload, register_folder=register)

        task = Job(enqueue)
        task.signals.result.connect(lambda jid: self.start_scan(Path(key), jid, reimport_emptied))
        task.signals.error.connect(lambda _: self.active_folders.discard(key))
        self.run_task(task)

    def start_scan(self, folder: Path, job_id: str, reimport_emptied: bool) -> None:
        """Run one durable scan and refresh dependent indexes after successful completion."""
        key, cache = str(folder), self.cache
        if self.closing or self.maintenance_mode or key in self.cancelled_folders:
            if key in self.cancelled_folders:
                self.run_task(
                    Job(
                        lambda cancel, progress: self.journal.update(
                            job_id, state="cancelled", message="Cancelled by user"
                        )
                    )
                )
            self.active_folders.discard(key)
            return
        successful = False
        indexed = 0

        def execute(
            cancel: threading.Event, progress: Callable[[str], None]
        ) -> tuple[int, int] | None:
            """Perform the requested cancellable operation in a background worker."""

            def operation(report: Callable[[str], None]) -> tuple[int, int]:
                """Perform the local operation while reporting progress and honoring cancellation."""

                def detail(value: ScanProgress) -> None:
                    """Publish scan counters and update the durable progress message."""
                    job.signals.detail.emit(value)
                    report(
                        f"{value.phase}: {value.completed}/{value.total} checked, {value.errors} errors"
                    )

                return scan(
                    self.store,
                    folder,
                    cache,
                    cancel,
                    report=detail,
                    register_folder=False,
                    reimport_emptied=reimport_emptied,
                )

            if key not in self.store.folders():
                self.journal.update(job_id, state="cancelled", message="Library folder was removed")
                return None
            return self.journal.run(job_id, cancel, operation, progress)

        job = Job(execute)

        def update_progress(detail: ScanProgress) -> None:
            """Schedule one gallery refresh when this scan has committed new photo records."""
            nonlocal indexed
            if not isValid(self.progress) or not isValid(self.import_refresh):
                return
            self.scan_progress(detail)
            if detail.indexed > indexed:
                indexed = detail.indexed
                if not self.import_refresh.isActive():
                    self.import_refresh.start()

        job.signals.detail.connect(update_progress)
        job.signals.error.connect(self.show_error)

        def ready(result: tuple[int, int] | None) -> None:
            """Apply a completed worker result only to the current view generation."""
            nonlocal successful
            successful = result is not None and not job.cancel.is_set()
            if not isValid(self.status):
                return
            if result is None:
                self.status.setText("Scan cancelled")
            else:
                self.status.setText(
                    f"Scan {'complete' if successful else 'cancelled'}: {result[0]:,} indexed, {result[1]} errors"
                )

        job.signals.result.connect(ready)

        def finished() -> None:
            """Release completed worker state and update the available controls."""
            self.jobs.discard(job)
            self.folder_scans.pop(key)
            self.active_folders.discard(key)
            if not isValid(self.cancel_button):
                return
            self.cancel_button.setEnabled(bool(self.jobs))
            self.cancel_button.setVisible(bool(self.jobs))
            if not self.closing and not self.maintenance_mode:
                pending_reimport = self.pending_folders.pop(key, None)
                if pending_reimport is not None:
                    self.import_folder(folder, saved=True, reimport_emptied=pending_reimport)
                if successful and not job.cancel.is_set():
                    self.request_ai_index()
                if not self.jobs:
                    self.import_refresh.stop()
                    self.progress.setVisible(False)
                    self.trim_cache()
                    self.configure_monitor()
                self.library_changed()
                if self.showing_people:
                    self.people_view.reload(live=True)

        job.signals.finished.connect(finished)
        self.jobs.add(job)
        self.folder_scans[key] = job
        self.cancel_button.setEnabled(True)
        self.cancel_button.setVisible(True)
        self.status.setText(f"Queued {folder}…")
        self.scan_pool.start(job)

    def cancel_jobs(self, resume: bool = False) -> None:
        """Cancel active scans while preserving explicit cancellation semantics."""
        self.pending_folders.clear()
        for job in self.jobs:
            if not job.cancel.is_set():
                job.cancel.resume_on_restart = resume
            job.cancel.set()
        if not resume:
            self.cancelled_folders.update(self.active_folders)
            # Jobs cancelled before QRunnable.run still need a durable terminal state.
            self.run_task(Job(lambda cancel, progress: self.cancel_queued_scans()))
        self.status.setText("Cancelling after the current file…")

    def cancel_queued_scans(self) -> None:
        """Retain explicit cancellation for matching queued scan journal entries."""
        self.journal.cancel_queued("scan", list(self.cancelled_folders))

    def show_error(self, message: str) -> None:
        """Display an operation failure unless the application is already closing."""
        if self.closing:
            return
        QMessageBox.warning(self, "pidx could not complete the operation", message)

    def open_photo(self, index: QtCore.QModelIndex) -> None:
        """Open the selected row with navigation across the full filtered catalog."""
        model = index.model()
        if index.isValid() and isinstance(model, PhotoModel):
            self.show_photo(index.row(), model.browse())

    def open_face_photo(self, photo_id: int) -> None:
        """Open the original directly by photo ID, including from face review."""
        self.show_photo(0, {"ranked_ids": (photo_id,)})

    def show_photo(
        self, position: int, browse: dict[str, object], *, start_video_ms: int | None = None
    ) -> None:
        """Open the original on a separate page of this window, preserving the gallery."""
        if self.closing or self.viewer is not None:
            return
        self.gallery_focus = self.focusWidget()
        self.gallery_fullscreen = self.isFullScreen()
        viewer = PhotoViewer(
            [],
            position,
            self.store,
            self.viewer_pool,
            self.pages,
            browse=browse,
            embedded=True,
            face_service=self.face_service,
            transcripts_enabled=True,
            captions_enabled=True,
            ocr_enabled=True,
            start_video_ms=start_video_ms,
            settings=self.settings,
        )
        self.viewer = viewer
        viewer.backRequested.connect(self.return_to_gallery)
        viewer.personNameRequested.connect(self.rename_viewer_person)
        viewer.transcriptRequested.connect(self.open_transcripts)
        viewer.captionRequested.connect(self.open_caption)
        viewer.ocrRequested.connect(self.open_ocr)
        viewer.name_conflict.mergeRequested.connect(self.people_view.merge_named_person)
        self.people_view.jobControlsChanged.connect(viewer.set_person_editing_available)
        viewer.set_person_editing_available(self.people_view.job_controls()[0])
        self.people_view.changed.connect(viewer.refresh_faces)
        self.pages.addWidget(viewer)
        self.pages.setCurrentWidget(viewer)
        viewer.update_fullscreen_button()
        viewer.canvas.setFocus()

    def open_caption(self, photo_id: int) -> None:
        """Open a caption editor scoped to the selected still image."""
        if self.closing or self.maintenance_mode or self.caption_dialog is not None:
            return
        dialog = CaptionDialog(
            self.caption_service,
            photo_id,
            lambda job, failed: self.run_task(job, on_error=failed),
            self,
        )
        self.caption_dialog = dialog

        def closed(result: int) -> None:
            """Release the editor and update an open caption search after saving."""
            self.caption_dialog = None
            filters = self.search_view.model.filters
            if (
                result == QDialog.DialogCode.Accepted
                and filters
                and filters.caption
                and not self.closing
            ):
                self.search_view.execute_search()

        dialog.finished.connect(closed)
        dialog.open()

    def open_transcripts(self, photo_id: int | None = None) -> None:
        """Open the local transcript reader for a video or the whole library."""
        if self.closing or self.maintenance_mode or self.transcript_dialog is not None:
            return
        dialog = TranscriptDialog(
            self.transcript_service,
            lambda job, failed: self.run_task(job, on_error=failed),
            self,
            photo_id,
        )
        self.transcript_dialog = dialog
        dialog.playRequested.connect(self.open_transcript_moment)

        def closed(_: int) -> None:
            """Release the dialog so another transcript search can be opened."""
            self.transcript_dialog = None

        dialog.finished.connect(closed)
        dialog.open()

    def open_ocr(self, photo_id: int | None = None) -> None:
        """Open recognized text for one still image or the Documents and screenshots batch."""
        if self.closing or self.maintenance_mode or self.ocr_dialog is not None:
            return
        dialog = OCRDialog(
            self.ocr_service,
            lambda job, failed: self.run_task(job, on_error=failed),
            self,
            photo_id,
        )
        self.ocr_dialog = dialog

        def closed(_: int) -> None:
            """Release the text dialog so another OCR action can be opened."""
            self.ocr_dialog = None

        dialog.finished.connect(closed)
        dialog.searchRequested.connect(self.focus_ocr_search)
        dialog.open()

    def focus_ocr_search(self) -> None:
        """Reveal the literal OCR text filter without requiring a semantic query."""
        self.return_to_gallery()
        self._select_section("Search")
        self.search_view.query.clear()
        self.search_view.filters_toggle.setChecked(True)
        self.search_view.ocr_text.setFocus()

    def open_transcript_moment(self, photo_id: int, start_ms: int) -> None:
        """Seek in the current video or open the matching video at its transcript timestamp."""
        viewer = self.viewer
        if viewer is not None and viewer.current is not None and viewer.current.id == photo_id:
            if viewer.video is not None:
                viewer.video.play_from(start_ms)
            return
        self.return_to_gallery()
        self.show_photo(0, {"ranked_ids": (photo_id,)}, start_video_ms=start_ms)

    def rename_viewer_person(self, person_id: int, name: str) -> None:
        """Queue a viewer name edit and show matches only on the originating photo."""
        viewer = self.viewer
        if viewer is None or self.closing:
            return
        generation = viewer.generation

        def show_matches(source_id: int, matches: list[PersonNameMatch]) -> None:
            """Keep a pending merge off the gallery and any subsequently opened photo."""
            if self.viewer is viewer and viewer.generation == generation and not self.closing:
                viewer.name_conflict.show_matches(source_id, matches)

        self.people_view.save_name(person_id, name, show_matches=show_matches)

    def return_to_gallery(self) -> None:
        """Restore the gallery immediately and retire the viewer after its jobs finish."""
        viewer = self.viewer
        if viewer is None:
            return
        self.viewer = None
        self.people_view.changed.disconnect(viewer.refresh_faces)
        self.people_view.jobControlsChanged.disconnect(viewer.set_person_editing_available)
        viewer.cancel_decode()
        self.pages.setCurrentWidget(self.library_page)
        self.pages.removeWidget(viewer)
        if not self.closing:
            if self.isFullScreen() != self.gallery_fullscreen:
                self.setWindowState(self.windowState() ^ Qt.WindowState.WindowFullScreen)
            focus = self.gallery_focus
            if focus is not None and isValid(focus) and focus.isVisible():
                focus.setFocus()
        self.gallery_focus = None
        self.retired_viewers.add(viewer)

        def dispose() -> None:
            """Release the finished viewer and refresh catalog changes from its favorite action."""
            self.retired_viewers.discard(viewer)
            if viewer.favorite_changes and not self.closing:
                for model in (
                    self.model,
                    self.search_view.model,
                    self.places_view.model,
                    self.autotags_view.model,
                    self.explore_view.model,
                    *(view.model for view in self.collections.values()),
                    *(model for _, model in self.timeline_view.days),
                ):
                    model.update_favorites(viewer.favorite_changes)
            viewer.deleteLater()

        if viewer.jobs:
            viewer.drained.connect(dispose)
        else:
            dispose()

    def context_menu(self, point: QtCore.QPoint) -> None:
        """Expose non-destructive actions for the current selection snapshot."""
        index = self.grid.indexAt(point)
        if not index.isValid():
            return
        rows = [item.row() for item in self.grid.selectedIndexes()]
        if index.row() not in rows:
            rows = [index.row()]
        snapshot = self.model.selection(rows)
        menu = QMenu(self)

        def mutate(operation: Callable[[list[int]], object]) -> None:
            """Resolve the selection snapshot and execute its catalog-only batch edit."""
            job = Job(lambda cancel, progress: operation(self.model.resolve_selection(snapshot)))
            job.signals.result.connect(lambda _: self.library_changed())
            self.run_task(job)

        library = LibraryService(self.store)
        menu.addAction("Toggle favorite", lambda: mutate(library.favorite))

        def album() -> None:
            """Prompt for a virtual album and assign the selected catalog photos."""
            name, accepted = QInputDialog.getText(
                self, "Add to album", "Existing or new album name:"
            )
            if accepted and name.strip():
                mutate(lambda ids: library.assign_album(ids, library.create_album(name)))

        menu.addAction("Add to album…", album)
        photo = self.model.photo_at(index.row())
        if photo is not None and photo.is_video:
            menu.addAction("Transcript…", lambda: self.open_transcripts(photo.id))
        elif photo is not None and not photo.trashed and not photo.missing:
            menu.addAction("Caption…", lambda: self.open_caption(photo.id))
            menu.addAction("Recognized text…", lambda: self.open_ocr(photo.id))
        if self.gallery_title.text() != "Videos":
            tags = TagService(self.store)
            menu.addAction(
                "Mark as document",
                lambda: mutate(
                    lambda ids: tags.set_manual_tag(
                        ids, "document", accepted=True, images_only=True
                    )
                ),
            )
            menu.addAction(
                "Exclude from Documents",
                lambda: mutate(
                    lambda ids: tags.set_manual_tag(
                        ids, "document", accepted=False, images_only=True
                    )
                ),
            )

        def trash() -> None:
            """Move selected records into recoverable catalog Trash without deleting files."""
            if (
                QMessageBox.question(
                    self,
                    "Catalog Trash",
                    f"Move {len(rows)} selected photos to catalog Trash? Original files remain untouched.",
                )
                == QMessageBox.StandardButton.Yes
            ):
                mutate(library.trash)

        menu.addAction("Move to catalog Trash…", trash)
        menu.exec(self.grid.viewport().mapToGlobal(point))

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        """Accept local folder URLs offered through drag-and-drop."""
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        """Queue the local photo folders dropped into the application."""
        for url in event.mimeData().urls():
            if url.isLocalFile() and Path(url.toLocalFile()).is_dir():
                self.add_photo_folder(Path(url.toLocalFile()))
        event.acceptProposedAction()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Defer closing until referenced background jobs have finished safely."""
        self.closing = True
        if self.caption_dialog is not None:
            self.caption_dialog.reject()
        if self.ocr_dialog is not None:
            self.ocr_dialog.reject()
        if self.transcript_dialog is not None:
            self.transcript_dialog.reject()
        self.return_to_gallery()
        self.monitor.stop()
        self.cache_timer.stop()
        self.import_refresh.stop()
        for view in self.extra_views.values():
            view.shutdown()
        self.cancel_jobs(resume=True)
        self.people_view.cancel(resume=True)
        self.search_view.shutdown()
        # Keep the event loop alive until workers finish, so queued signals remain safe.
        if (
            self.jobs
            or self.monitor.jobs
            or any(view.jobs for view in self.extra_views.values())
            or any(view.index_pool.activeThreadCount() for view in self.collections.values())
            or self.tasks
            or self.pool.activeThreadCount()
            or self.viewer_pool.activeThreadCount()
            or self.people_view.jobs
            or self.people_view.pool.activeThreadCount()
            or self.people_view.read_pool.activeThreadCount()
            or self.search_view.jobs
            or self.search_view.pool.activeThreadCount()
            or self.search_view.live_pool.activeThreadCount()
        ):
            self.status.setText("Finishing background work before closing…")
            event.ignore()
            QTimer.singleShot(100, self.close)
            return
        event.accept()
