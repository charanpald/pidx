"""Configure local work, manage caches, and stage verified catalog restores."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import replace
from pathlib import Path

from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import Qt, QThreadPool, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from focal.core.cache import ThumbnailCache
from focal.core.job_journal import JobJournal
from focal.core.jobs import Job
from focal.core.settings import AppConfig, load_app_config, save_app_config
from focal.database.store import BackgroundJob, Store
from focal.services.backup import BackupService
from focal.services.library import LibraryService
from focal.ui.accessibility import label_controls


class SettingsDialog(QDialog):
    """Manage appearance, library watches, worker limits, caches, and local jobs."""

    folderRemoved = Signal(str, bool)
    faceSettingsRequested = Signal()
    findFacesRequested = Signal()
    regroupFacesRequested = Signal()
    cancelFacesRequested = Signal()
    semanticSettingsRequested = Signal()

    def __init__(
        self,
        store: Store,
        cache: Path,
        busy: Callable[[], bool],
        maintenance: Callable[[bool], None],
        parent: QtWidgets.QWidget | None = None,
        *,
        theme: str = "System",
    ) -> None:
        """Build advanced controls around injected busy/maintenance guards and local storage."""
        super().__init__(parent)
        self.store, self.cache, self.busy, self.maintenance = store, cache, busy, maintenance
        self.config = AppConfig()
        self.photos_cleared = False
        self.restart = False
        self.closing = False
        self.complete_on_finish = False
        self.jobs: set[Job] = set()
        self.running: Job | None = None
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.journal = JobJournal(store)
        self.history_rows: list[BackgroundJob] = []
        self.retry_row: BackgroundJob | None = None
        self.setWindowTitle("pidx settings")
        self.resize(760, 650)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(14)
        title = QLabel("Settings")
        title.setObjectName("settingsTitle")
        layout.addWidget(title)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        appearance = QWidget()
        appearance_form = QFormLayout(appearance)
        self.theme = QComboBox()
        self.theme.addItems(["System", "Light", "Dark"])
        self.theme.setCurrentIndex(max(0, self.theme.findText(theme)))
        appearance_form.addRow("Theme", self.theme)
        general = QWidget()
        general_layout = QVBoxLayout(general)
        general_layout.setSpacing(12)
        monitoring = QGroupBox("Folder monitoring")
        form = QFormLayout(monitoring)
        general_layout.addWidget(monitoring)
        self.monitor = QCheckBox("Watch library folders and reconcile periodically")
        form.addRow(self.monitor)
        self.interval = QSpinBox()
        self.interval.setRange(10, 86400)
        self.interval.setSuffix(" seconds")
        form.addRow("Reconciliation interval", self.interval)
        self.debounce = QSpinBox()
        self.debounce.setRange(100, 10000)
        self.debounce.setSuffix(" ms")
        form.addRow("Filesystem debounce", self.debounce)
        indexing = QGroupBox("Indexing")
        form = QFormLayout(indexing)
        general_layout.addWidget(indexing)
        self.workers = QSpinBox()
        self.workers.setRange(1, 8)
        form.addRow("General background workers", self.workers)
        self.scan_workers = QSpinBox()
        self.scan_workers.setRange(1, 4)
        form.addRow("Concurrent folder scans", self.scan_workers)
        self.distance = QSpinBox()
        self.distance.setRange(0, 16)
        form.addRow("Similar-image Hamming distance", self.distance)
        models = QGroupBox("Local AI models")
        models_layout = QVBoxLayout(models)
        general_layout.addWidget(models)
        row = QHBoxLayout()
        semantic = QPushButton("Search && tag settings…")
        semantic.clicked.connect(self.semanticSettingsRequested.emit)
        row.addWidget(semantic)
        row.addStretch()
        models_layout.addLayout(row)
        note = QLabel(
            "Model downloads require your approval. Face and semantic indexing run locally."
        )
        note.setWordWrap(True)
        note.setProperty("settingsHint", True)
        models_layout.addWidget(note)
        general_layout.addStretch()
        self.tabs.addTab(general, "Background")
        people = QWidget()
        people_layout = QVBoxLayout(people)
        face_recognition = QGroupBox("Face recognition")
        recognition_layout = QVBoxLayout(face_recognition)
        self.face_settings = QPushButton("Face settings…")
        self.face_settings.clicked.connect(self.faceSettingsRequested.emit)
        recognition_layout.addWidget(self.face_settings, alignment=Qt.AlignmentFlag.AlignLeft)
        row = QHBoxLayout()
        self.find_faces = QPushButton("Find faces")
        self.find_faces.clicked.connect(self.findFacesRequested.emit)
        row.addWidget(self.find_faces)
        self.regroup_faces = QPushButton("Regroup suggestions")
        self.regroup_faces.clicked.connect(self.regroupFacesRequested.emit)
        row.addWidget(self.regroup_faces)
        self.cancel_faces = QPushButton("Cancel face indexing")
        self.cancel_faces.clicked.connect(self.cancelFacesRequested.emit)
        row.addWidget(self.cancel_faces)
        row.addStretch()
        recognition_layout.addLayout(row)
        self.face_status = QLabel()
        self.face_status.setWordWrap(True)
        self.face_status.setProperty("settingsHint", True)
        recognition_layout.addWidget(self.face_status)
        people_layout.addWidget(face_recognition)
        gallery = QGroupBox("People gallery")
        gallery_layout = QVBoxLayout(gallery)
        self.show_ignored_groups = QCheckBox("Show ignored groups")
        self.show_ignored_groups.setToolTip(
            "Include manually hidden people and groups below the minimum face count"
        )
        gallery_layout.addWidget(self.show_ignored_groups)
        people_layout.addWidget(gallery)
        people_layout.addStretch()
        self.tabs.addTab(people, "People")
        self.update_face_job_controls(False, False, False, False)
        libraries = QWidget()
        library_layout = QVBoxLayout(libraries)
        self.folders = QListWidget()
        self.folders.setAccessibleName("Monitored library folders")
        library_layout.addWidget(self.folders)
        row = QHBoxLayout()
        add = QPushButton("Add folder to library…")
        add.clicked.connect(self.add_folder)
        row.addWidget(add)
        remove = QPushButton("Stop monitoring selected folder")
        remove.clicked.connect(self.remove_folder)
        row.addWidget(remove)
        library_layout.addLayout(row)
        note = QLabel("Removing a watch keeps catalog records and original files.")
        note.setWordWrap(True)
        note.setProperty("settingsHint", True)
        library_layout.addWidget(note)
        self.clear_photos_button = QPushButton("Clear all photos…")
        self.clear_photos_button.clicked.connect(self.clear_photos)
        library_layout.addWidget(self.clear_photos_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.tabs.addTab(libraries, "Library folders")
        self.added_folders: list[str] = []
        cache_page = QWidget()
        cache_layout = QVBoxLayout(cache_page)
        storage = QGroupBox("Thumbnail storage")
        cache_layout.addWidget(storage)
        cache_layout.addStretch()
        cache_form = QFormLayout(storage)
        self.cache_path = QLineEdit()
        self.cache_path.setAccessibleName("Thumbnail cache directory")
        row = QHBoxLayout()
        row.addWidget(self.cache_path, 1)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self.choose_cache)
        row.addWidget(browse)
        cache_form.addRow("Thumbnail cache", row)
        self.cache_mb = QSpinBox()
        self.cache_mb.setRange(16, 1048576)
        self.cache_mb.setSuffix(" MiB")
        cache_form.addRow("Maximum thumbnail cache", self.cache_mb)
        clear = QPushButton("Clear thumbnail cache")
        clear.clicked.connect(self.clear_cache)
        cache_form.addRow(clear)
        text = QLabel(
            "Only managed thumbnails are evicted; visible items regenerate as needed. Face crops, embeddings, "
            "models and originals are not part of this cache. A new cache location must be empty or already managed by pidx."
        )
        text.setWordWrap(True)
        text.setProperty("settingsHint", True)
        cache_form.addRow(text)
        self.tabs.addTab(cache_page, "Cache")
        backups = QWidget()
        backup_page_layout = QVBoxLayout(backups)
        backup_group = QGroupBox("Catalog and assets")
        backup_page_layout.addWidget(backup_group)
        backup_page_layout.addStretch()
        backup_layout = QVBoxLayout(backup_group)
        self.include_models = QCheckBox("Include selected model weights in backup (can be large)")
        backup_layout.addWidget(self.include_models)
        create_backup = QPushButton("Create catalog and asset backup…")
        create_backup.clicked.connect(self.backup)
        backup_layout.addWidget(create_backup, alignment=Qt.AlignmentFlag.AlignLeft)
        restore = QPushButton("Restore backup and restart…")
        restore.clicked.connect(self.restore)
        backup_layout.addWidget(restore, alignment=Qt.AlignmentFlag.AlignLeft)
        note = QLabel(
            "Backups include catalog organization, face crops and embeddings. Originals, thumbnail caches "
            "and rebuildable vector snapshots are excluded. Restore is verified and staged, then applied before SQLite "
            "opens on restart. A before-restore.sqlite safety snapshot is retained; previous assets are not deleted."
        )
        note.setWordWrap(True)
        note.setProperty("settingsHint", True)
        backup_layout.addWidget(note)
        self.tabs.addTab(backups, "Backup && restore")
        jobs_page = QWidget()
        jobs_layout = QVBoxLayout(jobs_page)
        self.history = QListWidget()
        self.history.setAccessibleName("Recent local jobs")
        jobs_layout.addWidget(self.history)
        row = QHBoxLayout()
        refresh = QPushButton("Refresh job history")
        refresh.clicked.connect(self.reload)
        row.addWidget(refresh)
        retry = QPushButton("Retry selected failed/cancelled job")
        retry.clicked.connect(self.retry)
        row.addWidget(retry)
        jobs_layout.addLayout(row)
        self.tabs.addTab(appearance, "Appearance")
        self.tabs.addTab(jobs_page, "Jobs")
        self.status = QLabel("Loading settings…")
        self.status.setWordWrap(True)
        self.status.setProperty("settingsHint", True)
        layout.addWidget(self.status)
        footer = QHBoxLayout()
        self.cancel_operation = QPushButton("Cancel current operation")
        self.cancel_operation.clicked.connect(self.cancel)
        self.cancel_operation.setVisible(False)
        footer.addWidget(self.cancel_operation)
        footer.addStretch()
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        footer.addWidget(self.buttons)
        layout.addLayout(footer)
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setObjectName("saveSettings")
        self.setStyleSheet(
            """
            QLabel#settingsTitle { font-size: 24px; font-weight: 700; }
            QLabel[settingsHint="true"] { color: palette(placeholder-text); font-size: 12px; }
            QTabWidget::pane {
                background: palette(base);
                border: 1px solid palette(mid);
                border-radius: 8px;
                top: -1px;
            }
            QTabBar::tab {
                padding: 8px 14px;
                border-bottom: 2px solid transparent;
                color: palette(placeholder-text);
            }
            QTabBar::tab:selected {
                border-bottom-color: palette(highlight);
                color: palette(text);
                font-weight: 600;
            }
            QTabBar::tab:hover, QTabBar::tab:focus {
                background: palette(alternate-base);
                color: palette(text);
            }
            QGroupBox {
                background: palette(base); border: 1px solid palette(mid); border-radius: 8px;
                margin-top: 12px; padding: 12px; font-weight: 600;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 5px; }
            QGroupBox QWidget { font-weight: normal; }
            QSpinBox { min-height: 24px; min-width: 104px; max-width: 128px; }
            QListWidget { border: 1px solid palette(mid); border-radius: 7px; padding: 4px; }
            QListWidget::item { padding: 5px 7px; border-radius: 5px; }
            QPushButton#saveSettings:enabled {
                background: palette(highlight); color: palette(highlighted-text);
                border-color: palette(highlight); font-weight: 600;
            }
            QPushButton#saveSettings:focus:enabled { border-color: palette(highlighted-text); }
            """
        )
        label_controls(self)
        self.reload()

    def update_face_job_controls(
        self, configure: bool, find: bool, regroup: bool, cancel: bool
    ) -> None:
        """Update face setup and indexing controls from the current worker state."""
        self.face_settings.setEnabled(configure)
        self.find_faces.setEnabled(find)
        self.regroup_faces.setEnabled(regroup)
        self.cancel_faces.setEnabled(cancel)

    def track(self, job: Job, *, cancellable: bool = True) -> None:
        """Retain worker references and connect completion, failure, and UI-state handlers."""
        self.jobs.add(job)
        self.running = job
        self.tabs.setEnabled(False)
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(False)
        self.cancel_operation.setVisible(cancellable)
        job.signals.progress.connect(self.status.setText)

        def failed(message: str) -> None:
            """Display the worker failure while retaining existing catalog data."""
            self.maintenance(False)
            if not job.cancel.is_set() and not self.closing:
                QMessageBox.warning(self, "pidx settings", message.strip().splitlines()[-1])
                self.status.setText(
                    "Operation failed; the live catalog and originals were retained."
                )

        def finished() -> None:
            """Release completed worker state and update the available controls."""
            self.jobs.discard(job)
            if self.running is job:
                self.running = None
            self.tabs.setEnabled(True)
            self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(not self.jobs)
            self.cancel_operation.setVisible(False)
            if job.cancel.is_set() and not self.complete_on_finish:
                self.status.setText(
                    "Operation cancelled; completed indexing and existing data were retained."
                )
            if self.complete_on_finish and not self.jobs:
                self.done(QDialog.DialogCode.Accepted)
            elif self.closing and not self.jobs:
                self.maintenance(False)
                super(SettingsDialog, self).reject()

        job.signals.error.connect(failed)
        job.signals.finished.connect(finished)
        self.pool.start(job)

    def reload(self) -> None:
        """Load current records asynchronously and ignore obsolete view results."""
        if self.jobs:
            return
        job = Job(
            lambda cancel, progress: (
                load_app_config(self.store),
                self.store.folders(),
                self.journal.history(),
            )
        )

        def ready(result: tuple[AppConfig, list[str], list[BackgroundJob]]) -> None:
            """Apply a completed worker result only to the current view generation."""
            self.config, folders, self.history_rows = result
            cfg = self.config
            self.monitor.setChecked(cfg.monitoring)
            self.interval.setValue(cfg.reconcile_seconds)
            self.debounce.setValue(cfg.debounce_ms)
            self.workers.setValue(cfg.workers)
            self.scan_workers.setValue(cfg.scan_workers)
            self.distance.setValue(cfg.similar_distance)
            self.show_ignored_groups.setChecked(cfg.show_ignored_groups)
            self.cache_path.setText(cfg.cache_path or str(self.cache))
            self.cache_mb.setValue(cfg.cache_mb)
            self.folders.clear()
            self.folders.addItems(folders)
            self.history.clear()
            for row in self.history_rows:
                self.history.addItem(
                    f"{row.kind} · {row.state} · attempt {row.attempts}\n{row.key}\n{row.message}"
                )
            self.status.clear()

        job.signals.result.connect(ready)
        self.track(job)

    def choose_cache(self) -> None:
        """Choose an empty or already managed thumbnail cache directory."""
        path = QFileDialog.getExistingDirectory(self, "Choose empty or managed thumbnail cache")
        if path:
            self.cache_path.setText(path)

    def add_folder(self) -> None:
        """Choose a photo root to import after accepted settings are saved."""
        path = QFileDialog.getExistingDirectory(self, "Add photo folder")
        if path:
            self.added_folders.append(path)
            self.folders.addItem(path)

    def remove_folder(self) -> None:
        """Stop future monitoring of a saved root while retaining catalog records and originals."""
        item = self.folders.currentItem()
        if item:
            path = item.text()
            if path in self.added_folders:
                self.added_folders.remove(path)
                self.folders.takeItem(self.folders.row(item))
                return
            job = Job(lambda cancel, progress: LibraryService(self.store).remove_folder(path))

            def removed(roots_remain: bool) -> None:
                """Remove the displayed root and notify the scan coordinator after commit."""
                self.folders.takeItem(self.folders.row(item))
                self.folderRemoved.emit(path, roots_remain)

            job.signals.result.connect(removed)
            self.track(job)

    def clear_photos(self) -> None:
        """Confirm and run the atomic move of all catalog photos to recoverable Trash."""
        if self.jobs:
            return
        if (
            QMessageBox.warning(
                self,
                "Clear all photos?",
                "This will move every catalog photo to Trash, including missing photos. "
                "The active library will be empty, including Favorites, album contents, People "
                "and search results.\n\nOriginal files stay on disk. Restoring photos from "
                "Trash brings back their catalog edits and organization. This takes effect immediately.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        self.maintenance(True)
        self.status.setText("Moving all catalog photos to Trash…")
        job = Job(lambda cancel, progress: LibraryService(self.store).trash_all())

        def ready(count: int) -> None:
            """Report the committed move and release monitoring."""
            self.photos_cleared |= count > 0
            self.maintenance(False)
            self.status.setText(
                f"Moved {count:,} {'photo' if count == 1 else 'photos'} to catalog Trash."
                if count
                else "There are no photos to move to Trash."
            )

        job.signals.result.connect(ready)
        self.track(job, cancellable=False)

    def clear_cache(self) -> None:
        """Evict managed disk thumbnails while retaining originals and private AI assets."""
        job = Job(lambda cancel, progress: ThumbnailCache(self.store, self.cache).trim(0))
        job.signals.result.connect(
            lambda result: self.status.setText(
                f"Cleared {result[0]} thumbnails ({result[1] / 1024**2:.1f} MiB). Originals and AI assets retained."
            )
        )
        self.track(job)

    def backup(self) -> None:
        """Choose a destination and create a verified catalog/asset backup in a worker."""
        filename, _ = QFileDialog.getSaveFileName(
            self, "Create pidx backup", "pidx-backup.zip", "pidx backup (*.zip)"
        )
        if filename:
            include = self.include_models.isChecked()
            job = Job(
                lambda cancel, progress: BackupService(self.store).create(
                    Path(filename), cancel, progress, include
                )
            )
            self.track(job)

    def restore(self) -> None:
        """Confirm and stage a verified backup or restore selected catalog Trash entries."""
        if self.busy():
            QMessageBox.information(
                self,
                "Indexing is active",
                "Wait for background work to finish or cancel it before restoring.",
            )
            return
        filename, _ = QFileDialog.getOpenFileName(
            self, "Restore pidx backup", "", "pidx backup (*.zip)"
        )
        if not filename:
            return
        if (
            QMessageBox.question(
                self,
                "Replace catalog and restart",
                "Restore this catalog and restart pidx? "
                "Current organization will be replaced; original files remain untouched. A safety database snapshot will be retained.",
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        self.maintenance(True)

        def execute(cancel: threading.Event, progress: Callable[[str], None]) -> Path | None:
            """Perform the requested cancellable operation in a background worker."""
            try:
                return BackupService(self.store).prepare_restore(
                    Path(filename), self.cache, cancel, progress
                )
            except CancelledError:
                return None

        job = Job(execute)

        def ready(result: Path | None) -> None:
            """Apply a completed worker result only to the current view generation."""
            if result is not None:
                self.restart = True
                self.complete_on_finish = True
            else:
                self.maintenance(False)
                self.status.setText("Restore cancelled; current catalog retained.")

        job.signals.result.connect(ready)
        self.track(job)

    def retry(self) -> None:
        """Make a failed or cancelled local operation eligible for an explicit retry."""
        row = self.history.currentRow()
        if 0 <= row < len(self.history_rows):
            job_id = self.history_rows[row].id
            job = Job(lambda cancel, progress: self.journal.retry(job_id))

            def ready(result: BackgroundJob) -> None:
                """Apply a completed worker result only to the current view generation."""
                self.retry_row = result
                self.complete_on_finish = True

            job.signals.result.connect(ready)
            self.track(job)

    def cancel(self) -> None:
        """Request cancellation after the current non-interruptible operation."""
        if self.running:
            self.running.cancel.set()
            self.status.setText("Cancelling after the current operation…")

    def accept(self) -> None:
        """Validate and save the selected configuration before accepting the dialog."""
        if self.jobs:
            return
        cache_path = self.cache_path.text().strip()
        if cache_path == str(self.cache) and not self.config.cache_path:
            cache_path = ""
        config = replace(
            self.config,
            monitoring=self.monitor.isChecked(),
            reconcile_seconds=self.interval.value(),
            debounce_ms=self.debounce.value(),
            workers=self.workers.value(),
            scan_workers=self.scan_workers.value(),
            cache_path=cache_path,
            cache_mb=self.cache_mb.value(),
            similar_distance=self.distance.value(),
            show_ignored_groups=self.show_ignored_groups.isChecked(),
        )
        job = Job(lambda cancel, progress: save_app_config(self.store, config))

        def ready(_: object) -> None:
            """Apply a completed worker result only to the current view generation."""
            self.config = config
            self.complete_on_finish = True

        job.signals.result.connect(ready)
        self.track(job)

    def reject(self) -> None:
        """Cancel dialog work and wait until workers can release their references safely."""
        if self.jobs:
            self.closing = True
            self.cancel()
            return
        self.maintenance(False)
        super().reject()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Defer closing until referenced background jobs have finished safely."""
        if self.jobs:
            self.reject()
            event.ignore()
        else:
            super().closeEvent(event)
