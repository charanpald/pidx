"""Review suggested identities and serialize local face operations."""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable
from time import monotonic

from PySide6 import QtWidgets
from PySide6.QtCore import (
    QAbstractItemModel,
    QMimeData,
    QModelIndex,
    QPersistentModelIndex,
    QSignalBlocker,
    QSize,
    Qt,
    QThreadPool,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QDrag,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QIcon,
    QImage,
    QKeySequence,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from focal.ai.faces import FaceCard, FaceService, PersonCard, PersonNameMatch
from focal.ai.model_catalog import ModelManager
from focal.ai.models import (
    FaceConfig,
    FaceProvider,
    InsightFaceProvider,
    load_config,
    missing_dependencies,
    save_config,
)
from focal.core.job_journal import JobJournal
from focal.core.jobs import Job
from focal.ui.face_settings import FaceSettings
from focal.ui.icons import ui_icon

LIMIT = 100
PERSON_NAME_ROLE = Qt.ItemDataRole.UserRole + 1
FACE_PHOTO_ROLE = Qt.ItemDataRole.UserRole + 1
PERSON_DRAG_FORMAT = "application/x-pidx-person"


class PersonNameDelegate(QStyledItemDelegate):
    """Edit the name on its gallery card and leave the face count as display-only text."""

    renamed = Signal(int, str)

    def setEditorData(self, editor: QWidget, index: QModelIndex | QPersistentModelIndex) -> None:
        """Populate the text editor with the bare name and select it for replacement."""
        if isinstance(editor, QLineEdit):
            editor.setAccessibleName("Person name")
            editor.setText(index.data(PERSON_NAME_ROLE))
            editor.selectAll()

    def setModelData(
        self,
        editor: QWidget,
        model: QAbstractItemModel,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        """Send a changed name to the worker and keep the row unchanged until it succeeds."""
        if isinstance(editor, QLineEdit):
            name = editor.text().strip()
            if name and name != index.data(PERSON_NAME_ROLE):
                self.renamed.emit(index.data(Qt.ItemDataRole.UserRole), name)


class PeopleGallery(QListWidget):
    """Treat drops between group cards as merge requests without moving any list items."""

    mergeRequested = Signal(int, int)

    def startDrag(self, supported_actions: Qt.DropAction) -> None:
        """Drag the selected group by its stable catalog ID and show its crop."""
        item = self.currentItem()
        if item is None:
            return
        mime_data = QMimeData()
        mime_data.setData(PERSON_DRAG_FORMAT, str(item.data(Qt.ItemDataRole.UserRole)).encode())
        drag = QDrag(self)
        drag.setMimeData(mime_data)
        drag.setPixmap(item.icon().pixmap(self.iconSize()))
        drag.exec(Qt.DropAction.CopyAction)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        """Allow only drags that originated in this gallery while edits are available."""
        if (
            self.dragEnabled()
            and event.source() is self
            and event.mimeData().hasFormat(PERSON_DRAG_FORMAT)
        ):
            event.acceptProposedAction()
        else:
            event.ignore()

    def merge_target(self, event: QDropEvent) -> tuple[int, int] | None:
        """Resolve a drop onto a different card using viewport coordinates."""
        if (
            not self.dragEnabled()
            or event.source() is not self
            or not event.mimeData().hasFormat(PERSON_DRAG_FORMAT)
        ):
            return None
        item = self.itemAt(event.position().toPoint())
        if item is None:
            return None
        try:
            source_id = int(bytes(event.mimeData().data(PERSON_DRAG_FORMAT).data()))
        except ValueError:
            return None
        target_id = item.data(Qt.ItemDataRole.UserRole)
        return (source_id, target_id) if source_id != target_id else None

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        """Show an allowed drag cursor only when hovering over a valid destination."""
        if self.merge_target(event) is None:
            event.ignore()
        else:
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        """Submit a valid pair of group IDs for confirmation."""
        people = self.merge_target(event)
        if people is None:
            event.ignore()
            return
        event.acceptProposedAction()
        self.mergeRequested.emit(*people)


class PeopleView(QWidget):
    """Present paginated identities and serialize inference and correction jobs."""

    browsePerson = Signal(int, str)
    openFacePhoto = Signal(int)
    changed = Signal()
    indexingStarted = Signal(object)

    def __init__(
        self,
        service: FaceService,
        parent: QtWidgets.QWidget | None = None,
        provider_factory: Callable[[FaceConfig], FaceProvider] = InsightFaceProvider,
    ) -> None:
        """Build identity review controls around the injected face service and provider factory."""
        super().__init__(parent)
        self.service = service
        self.provider_factory = provider_factory
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)  # Model reuse and edits/inference are serialized.
        self.read_pool = QThreadPool(self)
        self.read_pool.setMaxThreadCount(1)
        self.live_refresh = QTimer(self)
        self.live_refresh.setInterval(1500)
        self.live_refresh.timeout.connect(self.refresh_indexed_people)
        self.jobs: set[Job] = set()
        self.mutations: set[Job] = set()
        self.running: Job | None = None
        self.index_paused = False
        self.pending_index = False
        self.provider: FaceProvider | None = None
        self.provider_config: FaceConfig | None = None
        self.config = FaceConfig()
        self.selected: PersonCard | None = None
        self.offset = self.face_offset = 0
        self.generation = self.face_generation = 0
        self.loaded_config = False
        self.dependencies_missing: list[str] = []
        self.people_records: list[PersonCard] = []
        layout = QVBoxLayout(self)
        title = QLabel("People · Local face recognition")
        title.setProperty("role", "pageHeading")
        layout.addWidget(title)
        controls = QHBoxLayout()
        self.configure = QPushButton("Face settings…")
        self.configure.clicked.connect(self.settings)
        controls.addWidget(self.configure)
        self.index_button = QPushButton("Find faces")
        self.index_button.clicked.connect(self.start_index)
        self.index_button.setEnabled(False)
        controls.addWidget(self.index_button)
        self.regroup_button = QPushButton("Regroup suggestions")
        self.regroup_button.clicked.connect(lambda: self.start_index(regroup=True))
        self.regroup_button.setEnabled(False)
        controls.addWidget(self.regroup_button)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel)
        self.cancel_button.setEnabled(False)
        controls.addWidget(self.cancel_button)
        self.show_ignored_groups = QCheckBox("Show ignored groups")
        self.show_ignored_groups.setToolTip(
            "Review manually hidden people and groups below the minimum face count"
        )
        self.show_ignored_groups.toggled.connect(self.ignored_groups_changed)
        controls.addWidget(self.show_ignored_groups)
        controls.addStretch()
        layout.addLayout(controls)
        self.status = QLabel("Loading face settings…")
        self.status.setWordWrap(True)
        self.status.setProperty("role", "mutedText")
        layout.addWidget(self.status)
        self.pages = QStackedWidget()
        self.gallery = QWidget()
        gallery_layout = QVBoxLayout(self.gallery)
        gallery_layout.setContentsMargins(0, 0, 0, 0)
        self.people = PeopleGallery()
        self.people.setObjectName("peopleGallery")
        self.people.setAccessibleName("People gallery, sorted by face count")
        self.people.setViewMode(QListWidget.ViewMode.IconMode)
        self.people.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.people.setMovement(QListWidget.Movement.Static)
        self.people.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)
        # Static icon layout leaves viewport drops disabled by default.
        self.people.viewport().setAcceptDrops(True)
        self.people.mergeRequested.connect(
            self.confirm_drop_merge, Qt.ConnectionType.QueuedConnection
        )
        self.people.setWrapping(True)
        self.people.setWordWrap(True)
        self.people.setIconSize(QSize(104, 104))
        self.people.setGridSize(QSize(152, 152))
        self.people.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        delegate = PersonNameDelegate(self.people)
        delegate.renamed.connect(self.save_name)
        self.people.setItemDelegate(delegate)
        self.people.itemDoubleClicked.connect(self.open_person)
        open_shortcut = QShortcut(self.people)
        open_shortcut.setKeys([QKeySequence(Qt.Key.Key_Return), QKeySequence(Qt.Key.Key_Enter)])
        open_shortcut.activated.connect(self.open_person)
        open_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        rename_shortcut = QShortcut(QKeySequence("F2"), self.people, self.rename)
        rename_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        self.people.currentRowChanged.connect(self.select_person)
        self.empty_groups = QLabel(
            "No visible groups. Choose Find faces or enable Show ignored groups "
            "to review hidden people and small groups."
        )
        self.empty_groups.setWordWrap(True)
        self.empty_groups.hide()
        gallery_layout.addWidget(self.empty_groups)
        gallery_layout.addWidget(self.people, 1)
        paging = QHBoxLayout()
        self.prev = QPushButton("Previous people")
        self.prev.clicked.connect(lambda: self.page_people(-1))
        self.next = QPushButton("Next people")
        self.next.clicked.connect(lambda: self.page_people(1))
        paging.addWidget(self.prev)
        paging.addWidget(self.next)
        gallery_layout.addLayout(paging)
        self.pages.addWidget(self.gallery)
        self.review = QWidget()
        review_layout = QVBoxLayout(self.review)
        review_layout.setContentsMargins(0, 0, 0, 0)
        review_header = QHBoxLayout()
        self.back_button = QPushButton("Back to People")
        self.back_button.clicked.connect(self.back_to_people)
        review_header.addWidget(self.back_button)
        self.heading = QLabel()
        self.heading.setProperty("role", "sectionHeading")
        review_header.addWidget(self.heading, 1)
        review_layout.addLayout(review_header)
        self.faces = QListWidget()
        self.faces.setObjectName("faceGallery")
        self.faces.setAccessibleName("Face matches, newest captures first")
        self.faces.setViewMode(QListWidget.ViewMode.IconMode)
        self.faces.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.faces.setIconSize(QSize(96, 96))
        self.faces.setGridSize(QSize(140, 140))
        self.faces.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.faces.itemSelectionChanged.connect(self.update_actions)
        self.faces.itemDoubleClicked.connect(self.open_face_photo)
        review_layout.addWidget(self.faces, 1)
        face_paging = QHBoxLayout()
        self.prev_faces = QPushButton("Previous faces")
        self.prev_faces.clicked.connect(lambda: self.page_faces(-1))
        self.next_faces = QPushButton("Next faces")
        self.next_faces.clicked.connect(lambda: self.page_faces(1))
        face_paging.addWidget(self.prev_faces)
        face_paging.addWidget(self.next_faces)
        self.ignored = QCheckBox("Include ignored")
        self.ignored.toggled.connect(lambda _: self.reload_faces())
        face_paging.addWidget(self.ignored)
        review_layout.addLayout(face_paging)
        self.pages.addWidget(self.review)
        layout.addWidget(self.pages, 1)
        actions = QHBoxLayout()
        self.person_actions: list[QPushButton] = []
        self.face_actions: list[QPushButton] = []
        self.rename_button = QPushButton("Rename…")
        self.rename_button.clicked.connect(self.rename)
        actions.addWidget(self.rename_button)
        self.person_visibility = QPushButton("Hide person")
        self.person_visibility.clicked.connect(self.toggle_person_visibility)
        self.person_actions.append(self.person_visibility)
        actions.addWidget(self.person_visibility)
        self.browse_button = QPushButton("Photos")
        self.browse_button.clicked.connect(self.browse)
        actions.addWidget(self.browse_button)
        merge_button = QPushButton("Merge into…")
        merge_button.clicked.connect(self.merge)
        self.person_actions.append(merge_button)
        actions.addWidget(merge_button)
        face_actions = QHBoxLayout()
        for text, callback in [
            ("Confirm", self.confirm),
            ("Split / reject", self.split),
            ("Assign to…", self.assign),
            ("Ignore", lambda: self.ignore(True)),
            ("Restore", lambda: self.ignore(False)),
        ]:
            button = QPushButton(text)
            button.clicked.connect(callback)
            self.face_actions.append(button)
            face_actions.addWidget(button)
        review_layout.addLayout(face_actions)
        layout.addLayout(actions)
        self.update_actions()
        job = Job(
            lambda cancel, progress: (
                load_config(self.service.store),
                missing_dependencies() if self.provider_factory is InsightFaceProvider else [],
            )
        )

        def loaded(result: tuple[FaceConfig, list[str]]) -> None:
            """Apply provider settings and dependency availability loaded by a worker."""
            config, self.dependencies_missing = result
            self.config_ready(config)

        job.signals.result.connect(loaded)
        self.submit(job)

    def submit(self, job: Job, mutation: bool = False, background: bool = False) -> None:
        """Serialize face jobs and retain mutation state until completion."""
        self.jobs.add(job)
        if mutation:
            self.mutations.add(job)
        job.signals.error.connect(self.index_error if background else self.error)

        def finished() -> None:
            """Release completed worker state and update the available controls."""
            self.jobs.discard(job)
            self.mutations.discard(job)
            self.update_actions()

        job.signals.finished.connect(finished)
        (self.pool if mutation else self.read_pool).start(job)
        self.update_actions()

    def error(self, message: str) -> None:
        """Report an operation failure without modifying original photos."""
        self.status.setText(
            "Operation failed. Your original photos and saved corrections are retained."
        )
        QMessageBox.warning(self, "Face recognition", message)

    def index_error(self, message: str) -> None:
        """Keep background face failures visible in People without interrupting browsing."""
        self.status.setText("Face indexing failed. " + message.strip().splitlines()[-1])

    def set_index_paused(self, paused: bool) -> None:
        """Stop in-progress inference at its next checkpoint and gate new face work."""
        self.index_paused = paused
        if paused:
            self.cancel(resume=True)
        self.update_actions()

    def config_ready(self, config: FaceConfig) -> None:
        """Apply face preferences and label unavailable optional inference dependencies."""
        self.config = config
        self.loaded_config = True
        self.status.setText(
            "Ready. Automatic groups are suggestions; review them before naming."
            if config.enabled
            else "Face recognition is disabled. Open Face settings to configure local models."
        )
        if config.enabled and self.dependencies_missing:
            self.status.setText(
                "Face detection unavailable: "
                + (
                    "use a Python installation with .[faces] or an AI-enabled standalone build"
                    if getattr(sys, "frozen", False)
                    else "install .[faces] dependencies"
                )
                + " (missing "
                + ", ".join(self.dependencies_missing)
                + "). Saved people and corrections remain usable."
            )
        self.update_actions()
        self.reload()

    def settings(self) -> None:
        """Open provider setup and serialize any accepted configuration changes."""
        dialog = FaceSettings(
            self.config, self, manager=ModelManager(self.service.assets.parent / "models")
        )
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        config = dialog.config
        job = Job(lambda cancel, progress: save_config(self.service.store, config))

        def ready(_: object) -> None:
            """Apply a completed worker result only to the current view generation."""
            self.provider = None
            self.provider_config = None
            self.config_ready(config)
            self.changed.emit()
            self.start_index()

        job.signals.result.connect(ready)
        self.submit(job, mutation=True)

    def start_index(self, regroup: bool = False) -> None:
        """Run enabled local inference or regrouping through the durable serialized face worker."""
        if (
            self.index_paused
            or not self.config.enabled
            or (self.dependencies_missing and not regroup)
        ):
            return
        if self.running is not None:
            if not regroup:
                self.pending_index = True
            return
        config = self.config

        def operation(
            cancel: threading.Event, progress: Callable[[str], None]
        ) -> tuple[int, int, int]:
            """Perform the local operation while reporting progress and honoring cancellation."""
            if regroup:
                report_photos("Grouping faces", 0, 0)
                return 0, 0, self.service.cluster(config.similarity, cancel, progress, regroup=True)
            if self.provider is None or self.provider_config != config:
                self.provider = self.provider_factory(config)
                self.provider_config = config
            grouped = 0
            next_grouping = 0.0
            first_checkpoint = min(config.minimum_faces, 16)

            def checkpoint(phase: str, checked: int, total: int) -> None:
                """Group an early sample, then periodically commit new face suggestions."""
                nonlocal grouped, next_grouping
                report_photos(phase, checked, total)
                if (
                    first_checkpoint <= checked < total
                    and not cancel.is_set()
                    and monotonic() >= next_grouping
                ):
                    report_photos("Grouping faces", checked, total)
                    grouped += self.service.cluster(config.similarity, cancel, progress)
                    next_grouping = monotonic() + 15
                    if not cancel.is_set():
                        report_photos(phase, checked, total)

            indexed, errors = self.service.index(
                self.provider, cancel, progress, photo_progress=checkpoint
            )
            if not cancel.is_set():
                report_photos("Grouping faces", 0, 0)
            grouped += self.service.cluster(config.similarity, cancel, progress)
            return indexed, errors, grouped

        def execute(
            cancel: threading.Event, progress: Callable[[str], None]
        ) -> tuple[int, int, int] | None:
            """Perform the requested cancellable operation in a background worker."""
            return JobJournal(self.service.store).execute(
                "faces",
                "library",
                {"regroup": regroup},
                cancel,
                lambda report: operation(cancel, report),
                progress,
            )

        job = Job(execute)
        report_photos = job.signals.indexing.emit
        self.running = job
        self.live_refresh.start()
        self.status.setText("Loading local models / processing faces…")
        job.signals.progress.connect(self.status.setText)
        job.signals.result.connect(
            lambda result: self.status.setText(
                "Face indexing paused; completed work is saved."
                if job.cancel.is_set() and job.cancel.resume_on_restart
                else "Cancelled before face processing started."
                if result is None
                else f"{'Cancelled' if job.cancel.is_set() else 'Complete'}: {result[0]} photos indexed, "
                f"{result[1]} errors, {result[2]} faces grouped. Review suggested matches."
            )
        )

        def finished() -> None:
            """Release completed worker state and update the available controls."""
            self.running = None
            self.live_refresh.stop()
            self.update_actions()
            self.reload()
            self.changed.emit()
            if self.pending_index:
                self.pending_index = False
                self.start_index()

        self.indexingStarted.emit(job)
        job.signals.finished.connect(finished)
        self.submit(job, mutation=True, background=True)

    def cancel(self, resume: bool = False) -> None:
        """Request cancellation after the current non-interruptible operation."""
        self.pending_index = False
        if self.running:
            if not self.running.cancel.is_set():
                self.running.cancel.resume_on_restart = resume
            self.running.cancel.set()
            self.status.setText("Cancelling after the current inference; completed work is saved…")

    def update_actions(self) -> None:
        """Enable face review actions only when their selections and workers permit them."""
        busy = bool(self.mutations) or self.running is not None
        self.configure.setEnabled(self.loaded_config and not busy)
        self.index_button.setEnabled(
            self.loaded_config
            and self.config.enabled
            and not busy
            and not self.index_paused
            and not self.dependencies_missing
        )
        self.regroup_button.setEnabled(
            self.loaded_config and self.config.enabled and not busy and not self.index_paused
        )
        self.cancel_button.setEnabled(self.running is not None)
        self.people.setDragEnabled(not busy)
        self.rename_button.setVisible(self.pages.currentWidget() is self.gallery)
        self.rename_button.setEnabled(self.selected is not None and not busy)
        hidden = self.selected is not None and self.selected.hidden
        self.person_visibility.setText("Restore person" if hidden else "Hide person")
        for button in self.person_actions:
            button.setEnabled(self.selected is not None and not busy)
        self.browse_button.setEnabled(self.selected is not None and not hidden and not busy)
        for button in self.face_actions:
            button.setEnabled(bool(self.faces.selectedItems()) and not busy)

    def refresh_indexed_people(self) -> None:
        """Read committed groups while indexing continues on the serialized writer."""
        if self.isVisible() and self.running and self.jobs == {self.running}:
            self.reload(live=True)

    def reload(self, *, live: bool = False) -> None:
        """Load current records asynchronously and ignore obsolete view results."""
        self.generation += 1
        generation, offset = self.generation, self.offset
        include_ignored = self.show_ignored_groups.isChecked()

        def read(
            cancel: threading.Event, progress: Callable[[str], None]
        ) -> tuple[list[PersonCard], list[QImage]]:
            """Read one page of identities and decode their private example crops in the worker."""
            cards = self.service.people(
                offset, LIMIT + 1, include_ignored=include_ignored, by_face_count=True
            )
            return cards, [
                QImage(card.example) if card.example else QImage() for card in cards[:LIMIT]
            ]

        job = Job(read)

        def ready(result: tuple[list[PersonCard], list[QImage]]) -> None:
            """Apply a completed worker result only to the current view generation."""
            if generation != self.generation:
                return
            cards, images = result
            self.next.setEnabled(len(cards) > LIMIT)
            self.prev.setEnabled(offset > 0)
            if live and self.people_records == cards[:LIMIT]:
                return
            selected_id = self.selected.id if self.selected else None
            self.people_records = cards[:LIMIT]
            with QSignalBlocker(self.people):
                self.people.clear()
                fallback = ui_icon("people", self.palette())
                for card, image in zip(self.people_records, images, strict=True):
                    suffix = " · Hidden" if card.hidden else ""
                    icon = fallback if image.isNull() else QIcon(QPixmap.fromImage(image))
                    item = QListWidgetItem(icon, f"{card.name} ({card.count:,}){suffix}")
                    item.setToolTip(
                        f"Person ID {card.id} · Double-click to open · Drag onto a group to merge"
                    )
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
                    item.setData(Qt.ItemDataRole.UserRole, card.id)
                    item.setData(PERSON_NAME_ROLE, card.name)
                    self.people.addItem(item)
                index = next(
                    (i for i, card in enumerate(self.people_records) if card.id == selected_id),
                    -1,
                )
                row = index if index >= 0 else (0 if cards else -1)
                self.people.setCurrentRow(row)
            self.empty_groups.setVisible(not cards)
            self.select_person(row)
            if self.pages.currentWidget() is self.review:
                if index >= 0:
                    self.reload_faces()
                else:
                    self.back_to_people()

        job.signals.result.connect(ready)
        self.submit(job)

    def ignored_groups_changed(self, checked: bool) -> None:
        """Reload identities with the explicit hidden-group review override."""
        self.ignored.setChecked(checked)
        self.offset = 0
        self.reload()

    def page_people(self, step: int) -> None:
        """Move identity pagination by one bounded page."""
        self.offset = max(0, self.offset + step * LIMIT)
        self.reload()

    def select_person(self, row: int) -> None:
        """Select an identity for gallery actions without opening its faces."""
        self.selected = self.people_records[row] if 0 <= row < len(self.people_records) else None
        self.update_actions()

    def open_person(self, item: QListWidgetItem | None = None) -> None:
        """Open the activated group's face gallery on its first page."""
        if item is not None:
            self.people.setCurrentItem(item)
        if self.selected is None:
            return
        self.face_offset = 0
        self.pages.setCurrentWidget(self.review)
        self.faces.setFocus()
        self.reload_faces()

    def back_to_people(self) -> None:
        """Return to the group gallery and discard any pending face page results."""
        self.face_generation += 1
        self.faces.clear()
        self.pages.setCurrentWidget(self.gallery)
        self.people.setFocus()
        self.update_actions()

    def page_faces(self, step: int) -> None:
        """Move the selected identity face list by one bounded page."""
        self.face_offset = max(0, self.face_offset + step * LIMIT)
        self.reload_faces()

    def reload_faces(self) -> None:
        """Load current face cards and their private crops in a worker."""
        if self.pages.currentWidget() is not self.review or self.selected is None:
            return
        self.face_generation += 1
        generation = self.face_generation
        self.faces.clear()
        self.prev_faces.setEnabled(False)
        self.next_faces.setEnabled(False)
        self.update_actions()
        person = self.selected
        offset, include = self.face_offset, self.ignored.isChecked()
        state = " · Hidden" if person.hidden else ""
        self.heading.setText(f"{person.name} ({person.count:,}){state}")

        def read(
            cancel: threading.Event, progress: Callable[[str], None]
        ) -> tuple[list[FaceCard], list[QImage]]:
            """Load the requested records or image data outside the GUI thread."""
            cards = self.service.faces(
                person_id=person.id,
                offset=offset,
                limit=LIMIT + 1,
                include_ignored=include,
                newest_first=True,
            )
            return cards, [QImage(card.thumbnail) for card in cards[:LIMIT]]

        job = Job(read)

        def ready(result: tuple[list[FaceCard], list[QImage]]) -> None:
            """Apply a completed worker result only to the current view generation."""
            if generation != self.face_generation:
                return
            cards, images = result
            self.prev_faces.setEnabled(offset > 0)
            self.next_faces.setEnabled(len(cards) > LIMIT)
            for card, image in zip(cards[:LIMIT], images):
                state = (
                    "Ignored"
                    if card.ignored
                    else "Hidden person"
                    if person.hidden
                    else "Below minimum"
                    if card.auto_ignored
                    else "Confirmed"
                    if card.locked
                    else "Suggested"
                )
                item = QListWidgetItem(
                    QIcon(QPixmap.fromImage(image)), f"{state}\nPhoto {card.photo_id}"
                )
                item.setData(Qt.ItemDataRole.UserRole, card.id)
                item.setData(FACE_PHOTO_ROLE, card.photo_id)
                self.faces.addItem(item)

        job.signals.result.connect(ready)
        self.submit(job)

    def open_face_photo(self, item: QListWidgetItem) -> None:
        """Open the original associated with the double-clicked face crop."""
        self.openFacePhoto.emit(item.data(FACE_PHOTO_ROLE))

    def ids(self) -> list[int]:
        """Return the face IDs explicitly selected for review or correction."""
        return [item.data(Qt.ItemDataRole.UserRole) for item in self.faces.selectedItems()]

    def edit(self, action: Callable) -> None:
        """Serialize a catalog edit and refresh dependent review views after completion."""
        job = Job(lambda cancel, progress: action())

        def ready(_: object) -> None:
            """Apply a completed worker result only to the current view generation."""
            self.reload()
            self.changed.emit()

        job.signals.result.connect(ready)
        self.submit(job, mutation=True)

    def browse(self) -> None:
        """Capture the current immutable filter and ordering state for navigation."""
        if self.selected:
            self.browsePerson.emit(self.selected.id, self.selected.name)

    def toggle_person_visibility(self) -> None:
        """Hide the selected person or restore them from the ignored-groups review."""
        person = self.selected
        if person is not None:
            self.edit(lambda: self.service.set_person_hidden(person.id, not person.hidden))

    def rename(self) -> None:
        """Open the inline name editor for the selected person while edits are available."""
        item = self.people.currentItem()
        if item is not None and not self.mutations and self.running is None:
            self.people.editItem(item)

    def prompt_name(self, person_id: int, name: str, parent: QWidget) -> None:
        """Prompt from the photo viewer and use the same serialized rename as People."""
        if self.mutations or self.running is not None:
            QMessageBox.information(
                parent, "Change person name", "Wait for face work to finish, then try again."
            )
            return
        value, accepted = QInputDialog.getText(
            parent, "Change person name", "Name for this person across all photos:", text=name
        )
        if accepted and value.strip() and value.strip() != name:
            self.save_name(person_id, value, dialog_parent=parent)

    def save_name(self, person_id: int, name: str, *, dialog_parent: QWidget | None = None) -> None:
        """Save a unique name or ask before merging into an existing named group."""
        if self.mutations or self.running is not None:
            return
        job = Job(lambda cancel, progress: self.service.rename(person_id, name))

        def ready(matches: list[PersonNameMatch]) -> None:
            """Refresh after a rename or confirm a merge while identity edits are disabled."""
            if job.cancel.is_set():
                return
            if not matches:
                self.reload()
                self.changed.emit()
                return
            target = matches[0]
            if len(matches) > 1:
                choices = {
                    f"{match.name} (person ID {match.id}{', hidden' if match.hidden else ''})": match
                    for match in matches
                }
                choice, accepted = QInputDialog.getItem(
                    dialog_parent or self,
                    "Matching people",
                    "Choose the group to merge into:",
                    list(choices),
                    editable=False,
                )
                if not accepted:
                    return
                target = choices[choice]
            label = f"{target.name} (person ID {target.id}{', hidden' if target.hidden else ''})"
            if (
                QMessageBox.question(
                    dialog_parent or self,
                    "Merge people?",
                    f"Merge the group you are naming into {label}?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel,
                )
                == QMessageBox.StandardButton.Yes
            ):
                self.edit(lambda: self.service.merge(person_id, target.id))

        job.signals.result.connect(ready)
        self.submit(job, mutation=True)

    def target(self, title: str) -> int | None:
        """Choose an existing identity as the destination of a manual correction."""
        value, accepted = QInputDialog.getInt(
            self,
            title,
            "Target person ID (hover over a card in the People gallery):",
            1,
            1,
            2147483647,
        )
        return value if accepted else None

    def confirm_drop_merge(self, source_id: int, target_id: int) -> None:
        """Confirm the direction of the drop before queuing a catalog merge."""
        if self.mutations or self.running is not None:
            return
        cards = {card.id: card for card in self.people_records}
        source, target = cards.get(source_id), cards.get(target_id)
        if source is None or target is None or source.id == target.id:
            return
        target_label = f"{target.name} (person ID {target.id}{', hidden' if target.hidden else ''})"
        if (
            QMessageBox.question(
                self,
                "Merge people?",
                f"Merge {source.name} (person ID {source.id}) into {target_label}?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            == QMessageBox.StandardButton.Yes
        ):
            self.edit(lambda: self.service.merge(source_id, target_id))

    def merge(self) -> None:
        """Merge selected identities through the serialized correction service."""
        if self.selected:
            source = self.selected.id
            target = self.target("Merge selected person into another")
            if target is not None:
                self.edit(lambda: self.service.merge(source, target))

    def assign(self) -> None:
        """Apply a selected identity or create a locked split, retaining negative matches."""
        faces = self.ids()
        target = self.target("Assign selected faces")
        if faces and target is not None:
            self.edit(lambda: self.service.assign(faces, target, reject_current=True))

    def split(self) -> None:
        """Create a separate locked identity from the selected faces."""
        faces = self.ids()
        if faces:
            self.edit(lambda: self.service.assign(faces, reject_current=True))

    def confirm(self) -> None:
        """Lock the selected suggested matches as explicit user corrections."""
        faces = self.ids()
        if faces:
            self.edit(lambda: self.service.confirm(faces))

    def ignore(self, ignored: bool) -> None:
        """Apply or restore explicit manual ignores without changing derived small-group suppression."""
        faces = self.ids()
        if faces:
            self.edit(lambda: self.service.ignore(faces, ignored))
