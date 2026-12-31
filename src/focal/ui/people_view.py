"""Review suggested identities and serialize local face operations."""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable
from dataclasses import replace
from time import monotonic

from PySide6 import QtWidgets
from PySide6.QtCore import (
    QAbstractItemModel,
    QMimeData,
    QModelIndex,
    QPersistentModelIndex,
    QPoint,
    QSignalBlocker,
    QSize,
    Qt,
    QThreadPool,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QContextMenuEvent,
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
    QMenu,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from focal.ai.faces import FaceCard, FaceService, MergeSuggestion, PersonCard, PersonNameMatch
from focal.ai.model_catalog import CATALOG, LICENSE_NOTICE, MODEL_GUIDE, ModelManager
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
from focal.ui.batch_people_review import BATCH_SIZE, BatchPeopleReviewDialog, BatchPreview
from focal.ui.face_settings import FaceSettings
from focal.ui.icons import ui_icon
from focal.ui.merge_review import MergeReviewDialog
from focal.ui.person_name import PersonNameConflict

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
            editor.setMaxLength(200)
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
    groupMenuRequested = Signal(QPoint)

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        """Target the clicked card or the current card for keyboard menu requests."""
        point = event.pos()
        if event.reason() == QContextMenuEvent.Reason.Keyboard:
            item = self.currentItem()
            if item is None:
                return
            point = self.visualItemRect(item).center()
        self.groupMenuRequested.emit(point)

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
    jobControlsChanged = Signal(bool, bool, bool, bool)
    statusChanged = Signal(str)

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
        self.merge_review_dialog: MergeReviewDialog | BatchPeopleReviewDialog | None = None
        self.merge_review_job: Job | None = None
        self.index_paused = False
        self.pending_index = False
        self.provider: FaceProvider | None = None
        self.provider_config: FaceConfig | None = None
        self.config = FaceConfig()
        self.selected: PersonCard | None = None
        self.show_ignored_groups = False
        self.offset = self.face_offset = 0
        self.generation = self.face_generation = 0
        self.loaded_config = False
        self.dependencies_missing: list[str] = []
        self.people_records: list[PersonCard] = []
        layout = QVBoxLayout(self)
        title = QLabel("People")
        title.setProperty("role", "pageHeading")
        layout.addWidget(title)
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
        self.people.setIconSize(QSize(104, 128))
        self.people.setGridSize(QSize(152, 176))
        self.people.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        delegate = PersonNameDelegate(self.people)
        delegate.renamed.connect(self.save_name)
        self.people.setItemDelegate(delegate)
        self.people.itemDoubleClicked.connect(self.open_person)
        self.people.groupMenuRequested.connect(self.person_menu)
        open_shortcut = QShortcut(self.people)
        open_shortcut.setKeys([QKeySequence(Qt.Key.Key_Return), QKeySequence(Qt.Key.Key_Enter)])
        open_shortcut.activated.connect(self.open_person)
        open_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        rename_shortcut = QShortcut(QKeySequence("F2"), self.people, self.rename)
        rename_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        self.people.currentRowChanged.connect(self.select_person)
        self.empty_groups = QLabel(
            "No visible groups. Open Settings → People to find faces or show ignored groups."
        )
        self.empty_groups.setWordWrap(True)
        self.empty_groups.hide()
        gallery_layout.addWidget(self.empty_groups)
        gallery_layout.addWidget(self.people, 1)
        self.name_conflict = PersonNameConflict()
        self.name_conflict.mergeRequested.connect(self.merge_named_person)
        gallery_layout.addWidget(self.name_conflict)
        self.merge_review_button = QPushButton("Review possible merges…")
        self.merge_review_button.setToolTip("Look for another group matching the selected person")
        self.merge_review_button.clicked.connect(self.review_possible_merges)
        self.batch_review_button = QPushButton("Batch People review…")
        self.batch_review_button.clicked.connect(lambda: self.review_people_batch())
        self.refine_review_button = QPushButton("Refine possible matches…")
        self.refine_review_button.setToolTip(
            "Recheck possible matches with a second local face model"
        )
        self.refine_review_button.clicked.connect(lambda: self.review_people_batch(refine=True))
        review_actions = QHBoxLayout()
        review_actions.addWidget(self.merge_review_button)
        review_actions.addWidget(self.batch_review_button)
        review_actions.addWidget(self.refine_review_button)
        review_actions.addStretch(1)
        gallery_layout.addLayout(review_actions)
        paging = QHBoxLayout()
        self.prev = QPushButton("Previous people")
        self.prev.clicked.connect(lambda: self.page_people(-1))
        self.next = QPushButton("Next people")
        self.next.clicked.connect(lambda: self.page_people(1))
        self.prev.hide()
        self.next.hide()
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
        self.face_actions: list[QPushButton] = []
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

    def submit(
        self,
        job: Job,
        mutation: bool = False,
        background: bool = False,
        *,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        """Serialize face jobs and retain mutation state until completion."""
        self.jobs.add(job)
        if mutation:
            self.mutations.add(job)
        job.signals.error.connect(on_error or (self.index_error if background else self.error))

        def finished() -> None:
            """Release completed worker state and update the available controls."""
            self.jobs.discard(job)
            self.mutations.discard(job)
            self.update_actions()

        job.signals.finished.connect(finished)
        (self.pool if mutation else self.read_pool).start(job)
        self.update_actions()

    def set_status(self, message: str) -> None:
        """Show face work feedback in People and any open Settings dialog."""
        self.status.setText(message)
        self.status.setVisible(bool(message))
        self.statusChanged.emit(message)

    def error(self, message: str) -> None:
        """Report an operation failure without modifying original photos."""
        self.set_status(
            "Operation failed. Your original photos and saved corrections are retained."
        )
        QMessageBox.warning(self, "Face recognition", message)

    def index_error(self, message: str) -> None:
        """Keep background face failures visible in People without interrupting browsing."""
        self.set_status("Face indexing failed. " + message.strip().splitlines()[-1])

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
        self.set_status(
            ""
            if config.enabled
            else "Face recognition is disabled. Configure local models in Settings → People."
        )
        if config.enabled and self.dependencies_missing:
            self.set_status(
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

    def settings(self, parent: QWidget | None = None) -> None:
        """Open provider setup and serialize any accepted configuration changes."""
        dialog = FaceSettings(
            self.config, parent or self, manager=ModelManager(self.service.assets.parent / "models")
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
        self.set_status("Loading local models / processing faces…")
        job.signals.progress.connect(self.set_status)
        job.signals.result.connect(
            lambda result: self.set_status(
                "Face indexing paused; completed work is saved."
                if job.cancel.is_set() and job.cancel.resume_on_restart
                else (
                    "Cancelled before face processing started."
                    if result is None
                    else f"{'Cancelled' if job.cancel.is_set() else 'Complete'}: {result[0]} photos indexed, "
                    f"{result[1]} errors, {result[2]} faces grouped. Review suggested matches."
                )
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
        if self.merge_review_dialog is not None:
            self.merge_review_dialog.reject()
        if self.running:
            if not self.running.cancel.is_set():
                self.running.cancel.resume_on_restart = resume
            self.running.cancel.set()
            self.set_status("Cancelling after the current inference; completed work is saved…")

    def job_controls(self) -> tuple[bool, bool, bool, bool]:
        """Return availability for model setup, detection, regrouping, and cancellation."""
        idle = not self.mutations and self.running is None
        configure = self.loaded_config and idle
        can_run = configure and self.config.enabled and not self.index_paused
        return (
            configure,
            can_run and not self.dependencies_missing,
            can_run,
            self.running is not None,
        )

    def update_actions(self) -> None:
        """Refresh Settings job controls and enable editing only when the worker is idle."""
        self.jobControlsChanged.emit(*self.job_controls())
        idle = not self.mutations and self.running is None
        self.people.setDragEnabled(idle)
        self.name_conflict.merge_button.setEnabled(idle)
        can_review_merges = self.selected is not None and not self.selected.hidden
        for button in (
            self.merge_review_button,
            self.batch_review_button,
            self.refine_review_button,
        ):
            button.setVisible(can_review_merges)
            button.setEnabled(idle and can_review_merges and self.merge_review_dialog is None)
        can_edit_faces = bool(self.faces.selectedItems()) and idle
        for button in self.face_actions:
            button.setEnabled(can_edit_faces)

    def refresh_indexed_people(self) -> None:
        """Read committed groups while indexing continues on the serialized writer."""
        if self.isVisible() and self.running and self.jobs == {self.running}:
            self.reload(live=True)

    def reload(self, *, live: bool = False) -> None:
        """Load current records asynchronously and ignore obsolete view results."""
        self.generation += 1
        generation, offset = self.generation, self.offset
        include_ignored = self.show_ignored_groups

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
            has_more = len(cards) > LIMIT
            show_paging = offset > 0 or has_more
            self.next.setVisible(show_paging)
            self.prev.setVisible(show_paging)
            self.next.setEnabled(has_more)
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
                        f"Person ID {card.id} · Double-click to open · Right-click for actions"
                        " · Drag onto a group to merge"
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

    def set_show_ignored_groups(self, checked: bool) -> None:
        """Apply the saved review preference and reload group visibility."""
        if checked == self.show_ignored_groups:
            return
        self.show_ignored_groups = checked
        with QSignalBlocker(self.ignored):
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
        if self.selected is None or self.name_conflict.source_id != self.selected.id:
            self.name_conflict.dismiss()
        self.update_actions()

    def person_menu(self, point: QPoint) -> None:
        """Open actions for the targeted group and discard actions if it goes away."""
        item = self.people.itemAt(point)
        if item is None:
            return
        self.people.setCurrentItem(item)
        person = self.selected
        if person is None:
            return
        menu = QMenu(self.people)

        def invoke(action: Callable[[], None], *, editing: bool = False) -> None:
            """Run only while the group under the menu remains the selected group."""
            if (
                self.selected is None
                or self.selected.id != person.id
                or self.pages.currentWidget() is not self.gallery
                or (editing and (self.mutations or self.running is not None))
            ):
                return
            action()

        menu.addAction("Open faces", lambda: invoke(self.open_person))
        menu.addAction("View photos", lambda: invoke(self.browse)).setEnabled(not person.hidden)
        menu.addSeparator()
        idle = not self.mutations and self.running is None
        menu.addAction("Rename…", lambda: invoke(self.rename, editing=True)).setEnabled(idle)
        menu.addAction("Merge into…", lambda: invoke(self.merge, editing=True)).setEnabled(idle)
        visibility_label = "Restore person" if person.hidden else "Hide person"
        menu.addAction(
            visibility_label, lambda: invoke(self.toggle_person_visibility, editing=True)
        ).setEnabled(idle)
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(self.people.viewport().mapToGlobal(point))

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
            for card, image in zip(cards[:LIMIT], images, strict=True):
                state = (
                    "Ignored"
                    if card.ignored
                    else (
                        "Hidden person"
                        if person.hidden
                        else (
                            "Below minimum"
                            if card.auto_ignored
                            else "Confirmed" if card.locked else "Suggested"
                        )
                    )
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
        if self.selected and not self.selected.hidden:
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
            self.name_conflict.dismiss()
            self.people.editItem(item)

    def save_name(
        self,
        person_id: int,
        name: str,
        *,
        show_matches: Callable[[int, list[PersonNameMatch]], None] | None = None,
    ) -> None:
        """Save a unique name or show matching groups inline in the originating view."""
        if self.mutations or self.running is not None:
            return
        job = Job(lambda cancel, progress: self.service.rename(person_id, name))

        def ready(matches: list[PersonNameMatch]) -> None:
            """Refresh after a rename or offer a merge in the active editing context."""
            if job.cancel.is_set():
                return
            if not matches:
                self.reload()
                self.changed.emit()
            elif show_matches is not None:
                show_matches(person_id, matches)
            elif (
                self.selected is not None
                and self.selected.id == person_id
                and self.pages.currentWidget() is self.gallery
            ):
                self.name_conflict.show_matches(person_id, matches)

        job.signals.result.connect(ready)
        self.submit(job, mutation=True)

    def merge_named_person(self, source_id: int, target_id: int) -> None:
        """Queue the explicitly selected destination on the face worker when idle."""
        if not self.mutations and self.running is None:
            self.edit(lambda: self.service.merge(source_id, target_id))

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

    def review_possible_merges(self) -> None:
        """Review each eligible duplicate of the selected group in one dialog."""
        person = self.selected
        if (
            person is None
            or person.hidden
            or self.mutations
            or self.running is not None
            or self.merge_review_dialog is not None
        ):
            return
        person_id, threshold = person.id, self.config.similarity
        dialog = MergeReviewDialog(self)
        self.merge_review_dialog = dialog
        current: MergeSuggestion | None = None
        skipped_person_ids: set[int] = set()
        reviewed = 0

        def failed(_: str) -> None:
            """End a failed review visibly while leaving prior decisions saved."""
            if self.merge_review_dialog is dialog:
                dialog.show_end("Could not finish merge review. Open it again to retry.")

        def find_next() -> None:
            """Recheck evidence against current membership and saved negative matches."""
            if self.merge_review_dialog is not dialog:
                return
            anchor_id, excluded = person_id, frozenset(skipped_person_ids)
            dialog.show_pending("Looking for possible merges…")

            def read(
                cancel: threading.Event, progress: Callable[[str], None]
            ) -> tuple[MergeSuggestion, QImage, QImage] | None:
                """Find the best remaining pair and decode its preview crops off the UI thread."""
                suggestion = self.service.suggest_merge(
                    anchor_id, threshold, cancel, excluded_person_ids=excluded
                )
                if suggestion is None or cancel.is_set():
                    return None
                return (
                    suggestion,
                    QImage(suggestion.source.thumbnail),
                    QImage(suggestion.target.thumbnail),
                )

            def ready(result: tuple[MergeSuggestion, QImage, QImage] | None) -> None:
                """Update the same dialog unless the reviewer has already cancelled."""
                nonlocal current
                if self.merge_review_dialog is not dialog or job.cancel.is_set():
                    return
                if result is None:
                    message = (
                        "No more possible merges."
                        if reviewed or skipped_person_ids
                        else ("No possible merges found for this group.")
                    )
                    dialog.show_end(message)
                    return
                current = result[0]
                dialog.show_suggestion(*result)

            def finished() -> None:
                """Release this lookup without disturbing a subsequent one."""
                if self.merge_review_job is job:
                    self.merge_review_job = None

            job = Job(read)
            self.merge_review_job = job
            job.signals.result.connect(ready)
            job.signals.finished.connect(finished)
            self.submit(job, mutation=True, on_error=failed)

        def decide(merge: bool) -> None:
            """Save the chosen action, then continue using the surviving group."""
            nonlocal current
            suggestion = current
            if suggestion is None:
                return
            current = None
            dialog.show_pending("Saving decision…")
            job = Job(lambda cancel, progress: self.service.decide_merge(suggestion, merge=merge))

            def saved(_: object) -> None:
                """Publish the correction and continue only while this review is open."""
                nonlocal person_id, reviewed
                if merge:
                    person_id = suggestion.target.person_id
                reviewed += 1
                self.reload()
                self.changed.emit()
                find_next()

            job.signals.result.connect(saved)
            self.submit(job, mutation=True, on_error=failed)

        def skip() -> None:
            """Pass over an unavailable preview without writing a catalog correction."""
            nonlocal current
            if current is not None:
                other = current.target if current.source.person_id == person_id else current.source
                skipped_person_ids.add(other.person_id)
                current = None
                find_next()

        dialog.decisionRequested.connect(decide)
        dialog.skipRequested.connect(skip)
        dialog.finished.connect(self.close_merge_review)
        dialog.open()
        find_next()

    def close_merge_review(self, _result: int) -> None:
        """Cancel the outstanding lookup and let any submitted decisions finish."""
        self.merge_review_dialog = None
        if self.merge_review_job is not None:
            self.merge_review_job.cancel.set()
        self.update_actions()

    def review_people_batch(self, *, refine: bool = False) -> None:
        """Review batches of candidates, optionally checked by an alternate local model."""
        person = self.selected
        if (
            person is None
            or person.hidden
            or self.mutations
            or self.running is not None
            or self.merge_review_dialog is not None
        ):
            return
        person_id, threshold = person.id, self.config.similarity
        config = self.config
        preset_id = "antelopev2" if config.preset == "buffalo_l" else "buffalo_l"
        preset = CATALOG[preset_id]
        manager = ModelManager(self.service.assets.parent / "models")
        allow_download = False
        if refine and not (manager.root / preset_id / "installation.json").is_file():
            allow_download = (
                QMessageBox.question(
                    self,
                    "Download face refinement model?",
                    f"Download {preset.title} ({preset.size_label}) for refinement?\n\n"
                    f"{LICENSE_NOTICE}\n\n{MODEL_GUIDE}",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel,
                )
                == QMessageBox.StandardButton.Yes
            )
            if not allow_download:
                return
        refiner: FaceProvider | None = None
        excluded_ids: set[int] = set()
        dialog = BatchPeopleReviewDialog(self)
        self.merge_review_dialog = dialog

        def failed(traceback: str) -> None:
            """Report an unsuccessful batch while keeping any staged choices available."""
            if self.merge_review_dialog is dialog:
                dialog.show_error(traceback.strip().splitlines()[-1])

        def load_batch() -> None:
            """Fetch the strongest remaining candidates using the current surviving identity."""
            if self.merge_review_dialog is not dialog:
                return
            anchor_id, excluded = person_id, frozenset(excluded_ids)
            dialog.set_busy("Looking for possible matches…")

            def read(
                cancel: threading.Event, progress: Callable[[str], None]
            ) -> tuple[list[BatchPreview], bool]:
                """Rank the next page and decode only its private preview images."""
                nonlocal refiner
                suggestions = self.service.suggest_merges(
                    anchor_id,
                    threshold - 0.04 if refine else threshold,
                    cancel,
                    limit=24 if refine else BATCH_SIZE + 1,
                    excluded_person_ids=excluded,
                )
                if refine and suggestions and not cancel.is_set():
                    if refiner is None:
                        progress(f"Preparing {preset.title}…")
                        installed = (
                            manager.install(
                                preset_id,
                                cancel,
                                lambda update: progress(
                                    f"{preset.title} · {update.stage}"
                                    + (
                                        f" ({update.received / update.total:.0%})"
                                        if update.total
                                        else ""
                                    )
                                ),
                                license_accepted=True,
                            )
                            if allow_download
                            else manager.inspect(preset_id, cancel)
                        )
                        if installed is None:
                            raise ValueError(
                                f"Repair {preset.title} in Face settings before refining matches."
                            )
                        if cancel.is_set():
                            return [], False
                        refiner = self.provider_factory(
                            replace(
                                config,
                                enabled=True,
                                preset=preset_id,
                                detector=str(installed.detector),
                                recognizer=str(installed.recognizer),
                                license_accepted=True,
                                license_note=LICENSE_NOTICE,
                            )
                        )
                    progress(f"Checking possible matches with {preset.title}…")
                    suggestions = self.service.refine_merge_suggestions(
                        suggestions, refiner, threshold, cancel
                    )
                previews = []
                for pair in suggestions[:BATCH_SIZE]:
                    if cancel.is_set():
                        return [], False
                    previews.append(
                        (pair, QImage(pair.source.thumbnail), QImage(pair.target.thumbnail))
                    )
                return previews, len(suggestions) > BATCH_SIZE

            def ready(result: tuple[list[BatchPreview], bool]) -> None:
                """Replace the visible rows only if this batch review remains open."""
                if self.merge_review_dialog is dialog and not job.cancel.is_set():
                    dialog.show_batch(anchor_id, *result)
                    if refine:
                        dialog.note.setText(
                            f"Checked with {preset.title}. Choose which groups to review."
                            if result[0]
                            else "No matches passed refinement in this shortlist."
                        )

            def update_progress(message: str) -> None:
                """Display progress while the user can still cancel the lookup."""
                if self.merge_review_dialog is dialog and not job.cancel.is_set():
                    dialog.note.setText(message)

            def finished() -> None:
                """Release this lookup without disturbing a subsequent one."""
                if self.merge_review_job is job:
                    self.merge_review_job = None

            job = Job(read)
            self.merge_review_job = job
            job.signals.progress.connect(update_progress)
            job.signals.result.connect(ready)
            job.signals.finished.connect(finished)
            self.submit(job, mutation=True, on_error=failed)

        def skip_batch() -> None:
            """Skip this page for the current review without editing any groups."""
            excluded_ids.update(pair.other(person_id).person_id for pair, _ in dialog.choices)
            load_batch()

        def apply_batch() -> None:
            """Commit explicit choices and advance after the entire transaction succeeds."""
            decisions = dialog.decisions()
            if not decisions:
                return
            dialog.set_busy("Saving decisions…")
            anchor_id = person_id
            page_ids = {pair.other(anchor_id).person_id for pair, _ in dialog.choices}
            job = Job(
                lambda cancel, progress: self.service.decide_merge_batch(anchor_id, decisions)
            )

            def saved(surviving_id: int) -> None:
                """Refresh the gallery and continue from the group kept by the decisions."""
                nonlocal person_id
                person_id = surviving_id
                excluded_ids.update(page_ids)
                self.reload()
                self.changed.emit()
                load_batch()

            job.signals.result.connect(saved)
            self.submit(job, mutation=True, on_error=failed)

        dialog.applyRequested.connect(apply_batch)
        dialog.skipRequested.connect(skip_batch)
        dialog.finished.connect(self.close_merge_review)
        dialog.open()
        load_batch()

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
