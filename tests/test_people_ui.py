"""Verify people ui behavior with synthetic local fixtures."""

from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image
from PySide6.QtCore import QEvent, QMimeData, QObject, QPoint, QPointF, Qt
from PySide6.QtGui import QContextMenuEvent, QDropEvent, QHelpEvent, QMouseEvent
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QToolTip,
)
from pytestqt.qtbot import QtBot
from sqlalchemy import inspect
from test_core import dataset
from test_faces import FakeProvider

from focal.ai.faces import FaceService
from focal.ai.models import Detection, FaceConfig, save_config
from focal.core.scanner import scan
from focal.core.search import SearchFilters
from focal.core.settings import AppConfig, load_app_config
from focal.database.store import Face, Person, Photo, Store
from focal.ui.face_settings import FaceSettings
from focal.ui.index_progress import IndexProgress
from focal.ui.main_window import MainWindow
from focal.ui.people_view import PERSON_DRAG_FORMAT, PeopleView
from focal.ui.photo_viewer import PhotoViewer
from focal.ui.settings_view import SettingsDialog


def open_group_menu(view: PeopleView, row: int) -> QMenu:
    """Send a right-click context request to a group card and return its visible menu."""
    viewport = view.people.viewport()
    position = view.people.visualItemRect(view.people.item(row)).center()
    QApplication.sendEvent(
        viewport,
        QContextMenuEvent(QContextMenuEvent.Reason.Mouse, position, viewport.mapToGlobal(position)),
    )
    menu = next((menu for menu in view.people.findChildren(QMenu) if menu.isVisible()), None)
    assert menu is not None
    return menu


def trigger_group_action(menu: QMenu, label: str) -> None:
    """Invoke a labeled menu action and dismiss the synthetic popup."""
    next(action for action in menu.actions() if action.text() == label).trigger()
    menu.close()


def test_people_shows_committed_groups_before_indexing_finishes(
    qtbot: QtBot, tmp_path: Path
) -> None:
    """Browse a supported group and its face crops while inference is still running."""

    # Arrange
    root = tmp_path / "photos"
    dataset(root, 5)
    store = Store(tmp_path / "db")
    scan(store, root, tmp_path / "cache", threading.Event())
    config = FaceConfig(enabled=True, minimum_faces=3)
    blocked, release = threading.Event(), threading.Event()

    class PausingProvider(FakeProvider):
        """Return matching faces and pause before the fourth photo commits."""

        def detect(self, image: Image.Image) -> list[Detection]:
            """Leave the first three faces available until the test releases inference."""
            self.calls += 1
            if self.calls == 4:
                blocked.set()
                if not release.wait(5):
                    raise TimeoutError("Face inference test did not release")
            return [Detection((0.1, 0.1, 0.6, 0.7), (1.0, 0.0, 0.0), 0.99)]

    view = PeopleView(FaceService(store), provider_factory=lambda config: PausingProvider())
    qtbot.addWidget(view)
    view.live_refresh.setInterval(20)
    view.show()
    qtbot.waitUntil(lambda: view.loaded_config and not view.jobs)
    view.config_ready(config)

    try:
        # Act
        view.start_index()
        qtbot.waitUntil(lambda: blocked.is_set() and view.people.count() == 1)
        view.people.itemDoubleClicked.emit(view.people.item(0))
        qtbot.waitUntil(lambda: view.faces.count() == 3)

        # Assert
        assert view.running is not None
        assert [card.count for card in view.people_records] == [3]
    finally:
        # Cleanup
        release.set()
        qtbot.waitUntil(lambda: not view.jobs)

    # Assert
    assert [card.count for card in view.people_records] == [5]
    assert view.faces.isVisible() and view.faces.count() == 5
    assert not view.live_refresh.isActive()


def test_people_pipeline_and_corrections_in_background(qtbot: QtBot, tmp_path: Path) -> None:
    """Verify people pipeline and corrections in background."""

    # Arrange
    root = tmp_path / "photos"
    dataset(root, 5)
    store = Store(tmp_path / "db")
    save_config(store, FaceConfig(minimum_faces=1))

    # Act
    scan(store, root, tmp_path / "cache", threading.Event())
    providers = []

    def factory(config: FaceConfig) -> FakeProvider:
        """Create the injected test provider and record its worker-thread construction."""
        provider = FakeProvider()
        providers.append(provider)
        return provider

    service = FaceService(store)
    view = PeopleView(service, provider_factory=factory)
    qtbot.addWidget(view)
    view.show()
    qtbot.waitUntil(lambda: view.loaded_config)

    # Assert
    assert not view.job_controls()[1]

    # Arrange
    view.config_ready(replace(FaceConfig(minimum_faces=1), enabled=True))
    progress = IndexProgress("Face indexing")
    qtbot.addWidget(progress)
    view.indexingStarted.connect(progress.track)

    # Act
    view.start_index()
    shown_during_work = progress.isVisible()
    qtbot.waitUntil(lambda: view.running is None and view.people.count() == 2, timeout=5000)
    view.people.itemDoubleClicked.emit(view.people.item(0))
    qtbot.waitUntil(lambda: view.faces.count() == 3)

    # Assert
    assert shown_during_work
    assert progress.isHidden()
    assert progress.label.text() == "Face indexing · Grouping faces"
    assert "Suggested" in view.faces.item(0).text()
    assert [view.people.item(i).text() for i in range(2)] == [
        f"Person {card.id} ({count})"
        for card, count in zip(view.people_records, (3, 2), strict=True)
    ]

    assert view.people.isWrapping()
    assert all(card.example for card in view.people_records)
    assert all(not view.people.item(row).icon().isNull() for row in range(view.people.count()))

    # Arrange
    face_id = view.faces.item(0).data(Qt.ItemDataRole.UserRole)
    view.faces.item(0).setSelected(True)
    view.confirm()
    qtbot.waitUntil(
        lambda: any("Confirmed" in view.faces.item(i).text() for i in range(view.faces.count()))
    )
    qtbot.waitUntil(lambda: not view.jobs)
    view.back_button.click()
    view.activateWindow()
    qtbot.waitUntil(view.people.hasFocus)

    # Act
    qtbot.keyClick(view.people, Qt.Key.Key_F2)
    editor = view.people.findChild(QLineEdit)

    # Assert
    assert editor is not None
    assert editor.selectedText() == view.people_records[0].name

    # Act
    qtbot.keyClicks(editor, "Discarded")
    qtbot.keyClick(editor, Qt.Key.Key_Escape)
    qtbot.waitUntil(lambda: view.people.findChild(QLineEdit) is None)

    # Assert
    assert view.people.item(0).text() == f"{view.people_records[0].name} (3)"
    assert not view.mutations

    # Act
    trigger_group_action(open_group_menu(view, 0), "Rename…")
    editor = view.people.findChild(QLineEdit)
    assert editor is not None
    qtbot.keyClicks(editor, "Alice")
    qtbot.keyClick(editor, Qt.Key.Key_Return)
    qtbot.waitUntil(
        lambda: any("Alice" in view.people.item(i).text() for i in range(view.people.count()))
    )
    qtbot.waitUntil(lambda: not view.jobs)
    # Assert
    assert view.people.item(0).text() == "Alice (3)"

    # A second pass reuses the loaded provider and detection cache.
    # Act
    view.start_index()
    qtbot.waitUntil(lambda: view.running is None)

    # Assert
    assert len(providers) == 1
    assert providers[0].calls == 5

    # Act
    qtbot.waitUntil(lambda: not view.jobs)

    # Assert
    assert face_id in [f.id for f in service.faces()]

    # Cleanup
    view.close()


def test_people_sort_by_face_count_and_thumbnails_by_capture_date(
    qtbot: QtBot, tmp_path: Path
) -> None:
    """Count multiple detections per photo and show the selected person's latest capture first."""

    # Arrange
    root = tmp_path / "photos"
    dataset(root, 5)
    store = Store(tmp_path / "db")
    save_config(store, FaceConfig(minimum_faces=1))
    scan(store, root, tmp_path / "cache", threading.Event())
    service = FaceService(store)
    service.index(FakeProvider(), threading.Event())
    service.cluster(0.7, threading.Event())
    large, small = service.people()
    older, newer = service.faces(person_id=small.id)
    latest = service.faces(person_id=large.id)[0]
    with store.session.begin() as session:
        session.get_one(Photo, latest.photo_id).capture = "2026-04-12T10:20:30"
        session.get_one(Photo, newer.photo_id).capture = "2025-04-12T10:20:30"
        source = session.get_one(Face, older.id)
        fields = {
            column.key: getattr(source, column.key)
            for column in inspect(Face).column_attrs
            if column.key not in {"id", "ordinal"}
        }
        for ordinal in (10, 11):
            session.add(Face(**fields, ordinal=ordinal))
    view = PeopleView(service)
    qtbot.addWidget(view)

    # Act
    view.show()
    view.reload()
    qtbot.waitUntil(lambda: len(view.people_records) == 2)
    view.people.setFocus()
    qtbot.keyClick(view.people, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: view.faces.count() == 4)
    face_ids = [view.faces.item(i).data(Qt.ItemDataRole.UserRole) for i in range(4)]

    # Assert
    assert large.count > small.count
    assert [(card.id, card.count) for card in view.people_records] == [(small.id, 4), (large.id, 3)]
    assert view.people.iconSize().height() > view.people.iconSize().width()
    assert face_ids[:2] == [newer.id, older.id]

    # Cleanup
    view.close()
    view.pool.waitForDone()


def test_people_photos_filter_and_viewer(qtbot: QtBot, tmp_path: Path) -> None:
    """Open a face's original and verify person-scoped browsing."""

    # Arrange
    root = tmp_path / "photos"
    dataset(root)
    store = Store(tmp_path / "db")
    save_config(store, FaceConfig(minimum_faces=1))
    scan(store, root, tmp_path / "cache", threading.Event())
    service = FaceService(store)
    service.index(FakeProvider(), threading.Event())
    service.cluster(0.7, threading.Event())
    person = service.people(by_face_count=True)[1]
    window = MainWindow(store, tmp_path / "cache")
    qtbot.addWidget(window)
    window.show()

    # Act
    window.sidebar.setCurrentItem(window.sidebar.findItems("People", Qt.MatchFlag.MatchExactly)[0])
    qtbot.waitUntil(lambda: window.people_view.people.count() == 2)

    # Assert
    assert window.showing_people
    people_view = window.people_view
    assert people_view.people.isVisible()
    assert not people_view.faces.isVisible()

    # Arrange
    groups = people_view.people
    faces = people_view.faces
    group = groups.item(1)
    position = groups.visualItemRect(group).center()

    # Act
    qtbot.mouseClick(groups.viewport(), Qt.MouseButton.LeftButton, pos=position)

    # Assert
    assert groups.currentItem() is group
    assert faces.count() == 0
    assert not faces.isVisible()
    assert groups.findChild(QLineEdit) is None

    # Act
    qtbot.mouseDClick(groups.viewport(), Qt.MouseButton.LeftButton, pos=position)
    qtbot.waitUntil(lambda: faces.count() == 2)

    # Assert
    assert faces.isVisible()
    assert not groups.isVisible()
    assert people_view.selected == person

    # Arrange
    expected_id = service.faces(person_id=person.id)[1].photo_id
    expected = next(photo for photo in store.page() if photo.id == expected_id)
    position = faces.visualItemRect(faces.item(1)).center()

    # Act
    qtbot.mouseClick(faces.viewport(), Qt.MouseButton.LeftButton, pos=position)

    # Assert
    assert window.viewer is None

    # Act
    qtbot.mouseDClick(faces.viewport(), Qt.MouseButton.LeftButton, pos=position)
    embedded = window.viewer
    assert embedded is not None
    qtbot.waitUntil(lambda: embedded.current is not None)

    # Assert
    assert embedded.current is not None and embedded.current.id == expected.id
    assert embedded.scene.width() == expected.width
    assert embedded.scene.height() == expected.height

    # Act
    embedded.back_button.click()

    # Assert
    assert faces.isVisible()
    assert not groups.isVisible()

    # Act
    people_view.back_button.click()

    # Assert
    assert groups.isVisible()
    assert groups.currentItem() is group
    assert not faces.isVisible()

    # Arrange
    groups.setCurrentRow(0)

    # Act
    trigger_group_action(open_group_menu(people_view, 1), "View photos")
    qtbot.waitUntil(lambda: window.model.total == 2)

    # Assert
    assert window.model.person_id == person.id
    assert not window.people_view.isVisible()

    # Arrange
    viewer = PhotoViewer(
        [],
        0,
        store,
        window.viewer_pool,
        window,
        browse=dict(query="", favorites=False, sort="capture", person_id=person.id),
    )
    qtbot.addWidget(viewer)
    viewer.show()

    # Act
    qtbot.waitUntil(lambda: viewer.current is not None)

    # Assert
    assert viewer.total == 2
    assert len(viewer.scene.items()) == 1

    # Cleanup
    viewer.close()

    # Act
    window.sidebar.setCurrentRow(0)
    qtbot.waitUntil(lambda: window.model.total == 4)

    # Assert
    assert window.model.person_id is None

    # Act / Assert
    qtbot.waitUntil(lambda: not window.people_view.jobs and not window.model.jobs)
    window.close()


def test_model_settings_acceptance_resets_when_paths_change(qtbot: QtBot, tmp_path: Path) -> None:
    """Verify model settings acceptance resets when paths change."""

    # Arrange
    dialog = FaceSettings(
        FaceConfig(
            license_accepted=True,
            license_note="fixture",
            detector=str(tmp_path / "det.onnx"),
            recognizer=str(tmp_path / "rec.onnx"),
        )
    )

    # Act
    qtbot.addWidget(dialog)

    # Assert
    assert dialog.license_ack.isChecked()

    # Act
    dialog.detector.textEdited.emit(str(tmp_path / "replacement.onnx"))

    # Assert
    assert not dialog.license_ack.isChecked()
    # Disabling is always possible, even when optional model files are absent.
    # Act
    dialog.accept()

    # Assert
    assert not dialog.config.enabled


def test_missing_optional_dependencies_disable_detection(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify missing optional dependencies disable detection."""

    # Arrange
    import focal.ui.people_view as people_module

    # Act
    monkeypatch.setattr(people_module, "missing_dependencies", lambda: ["insightface"])
    service = FaceService(Store(tmp_path / "db"))
    view = PeopleView(service)
    qtbot.addWidget(view)
    qtbot.waitUntil(lambda: view.loaded_config)
    view.config_ready(replace(FaceConfig(minimum_faces=1), enabled=True))

    # Assert
    assert not view.job_controls()[1]
    assert "unavailable" in view.status.text()
    # Existing catalog corrections and pure-local regrouping do not require inference packages.
    assert view.job_controls()[2]

    # Act
    view.start_index()

    # Assert
    assert view.running is None

    # Act / Assert
    qtbot.waitUntil(lambda: not view.jobs)
    view.close()


def test_hide_person_preserves_corrections_and_can_be_undone(qtbot: QtBot, tmp_path: Path) -> None:
    """Keep a hidden identity out of browsing and preserve its matches through regrouping."""
    # Arrange
    root = tmp_path / "photos"
    dataset(root, 5)
    store = Store(tmp_path / "catalog.sqlite")
    save_config(store, FaceConfig(minimum_faces=1))
    cancel = threading.Event()
    scan(store, root, tmp_path / "cache", cancel)
    service = FaceService(store)
    service.index(FakeProvider(), cancel)
    service.cluster(0.7, cancel)
    first, _ = service.people()
    service.rename(first.id, "Hidden identity")
    # Leave a suggestion unlocked to verify regrouping preserves hidden memberships too.
    with store.session.begin() as session:
        face = session.get_one(Face, service.faces(person_id=first.id)[0].id)
        face.locked = False
    original_faces = service.faces(person_id=first.id)
    view = PeopleView(service)
    qtbot.addWidget(view)
    view.show()
    view.reload()
    qtbot.waitUntil(lambda: not view.jobs and view.selected is not None)

    # Act
    trigger_group_action(open_group_menu(view, 0), "Hide person")
    qtbot.waitUntil(lambda: not view.jobs and view.people.count() == 1)
    service.cluster(0.7, cancel, regroup=True)
    filtered = store.page(filters=SearchFilters(person="Hidden identity"))
    hidden_faces = service.faces(person_id=first.id, include_ignored=True)
    normal_faces = service.faces(person_id=first.id)

    # Assert
    assert not filtered
    assert not normal_faces
    assert [(face.id, face.locked, face.ignored) for face in hidden_faces] == [
        (face.id, face.locked, face.ignored) for face in original_faces
    ]

    # Act
    view.set_show_ignored_groups(True)
    qtbot.waitUntil(lambda: not view.jobs and view.people.count() == 2)
    menu = open_group_menu(view, 0)
    photos_action = next(action for action in menu.actions() if action.text() == "View photos")

    # Assert
    assert view.people.currentItem().text() == "Hidden identity (3) · Hidden"
    assert not photos_action.isEnabled()
    assert any(action.text() == "Restore person" for action in menu.actions())

    # Act
    trigger_group_action(menu, "Restore person")
    qtbot.waitUntil(
        lambda: not view.jobs and view.selected is not None and not view.selected.hidden
    )
    view.set_show_ignored_groups(False)
    qtbot.waitUntil(lambda: not view.jobs and view.people.count() == 2)
    restored_faces = service.faces(person_id=first.id)
    restored_photos = store.page(filters=SearchFilters(person="Hidden identity"))

    # Assert
    assert restored_faces == original_faces
    assert {photo.id for photo in restored_photos} == {face.photo_id for face in original_faces}

    # Cleanup
    view.close()


def test_people_settings_save_hidden_group_review_preference(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Configure group visibility and find face controls in the main Settings dialog."""
    # Arrange
    store = Store(tmp_path / "db")
    window = MainWindow(store, tmp_path / "cache", AppConfig(monitoring=False))
    qtbot.addWidget(window)
    window.show()
    window.show_people()
    qtbot.waitUntil(lambda: window.people_view.loaded_config and not window.people_view.jobs)
    control_states: list[tuple[bool, bool, bool, bool]] = []

    def save_people_settings(dialog: SettingsDialog) -> int:
        """Select the People tab and save its group review preference."""
        dialog.show()
        qtbot.waitUntil(lambda: not dialog.jobs)
        index = next(i for i in range(dialog.tabs.count()) if dialog.tabs.tabText(i) == "People")
        dialog.tabs.setCurrentIndex(index)
        control_states.append(
            (
                dialog.face_settings.isEnabled(),
                dialog.find_faces.isEnabled(),
                dialog.regroup_faces.isEnabled(),
                dialog.cancel_faces.isEnabled(),
            )
        )
        dialog.show_ignored_groups.setChecked(True)
        dialog.accept()
        qtbot.waitUntil(lambda: dialog.result() == QDialog.DialogCode.Accepted)
        return dialog.result()

    monkeypatch.setattr(SettingsDialog, "exec", save_people_settings)

    # Act
    window.settings_dialog()
    saved = load_app_config(store)
    gallery_buttons = [
        button.text()
        for button in window.people_view.findChildren(QPushButton)
        if button.isVisible()
    ]

    # Assert
    assert saved.show_ignored_groups
    assert window.people_view.show_ignored_groups
    assert control_states == [(True, False, False, False)]
    assert gallery_buttons == []

    # Cleanup
    window.close()
    qtbot.waitUntil(lambda: not window.isVisible())


@pytest.mark.parametrize("drop_case", ["confirm", "cancel", "same group", "empty", "external"])
def test_drag_group_onto_another_group(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drop_case: str
) -> None:
    """Request merges only for valid internal drops and edit the catalog on confirmation."""
    # Arrange
    root = tmp_path / "photos"
    dataset(root, 5)
    store = Store(tmp_path / "db")
    save_config(store, FaceConfig(minimum_faces=1))
    scan(store, root, tmp_path / "cache", threading.Event())
    service = FaceService(store)
    service.index(FakeProvider(), threading.Event())
    service.cluster(0.7, threading.Event())
    target, source = service.people(by_face_count=True)
    original_face_ids = {face.id for face in service.faces()}
    view = PeopleView(service)
    qtbot.addWidget(view)
    view.show()
    qtbot.waitUntil(lambda: view.people.count() == 2 and not view.jobs)
    prompts: list[str] = []
    valid_drop = drop_case in ("confirm", "cancel")
    mime_data = QMimeData()
    mime_data.setData(PERSON_DRAG_FORMAT, str(source.id).encode())
    row = 1 if drop_case == "same group" else 0
    position = view.people.visualItemRect(view.people.item(row)).center()
    if drop_case == "empty":
        position = QPoint(-1, -1)

    external_source = QObject(view)

    class GroupDrop(QDropEvent):
        """Supply an internal drag source in the offscreen drop event."""

        def source(self) -> QObject:
            """Identify the gallery for internal drops only."""
            return external_source if drop_case == "external" else view.people

    def question(
        parent: PeopleView,
        title: str,
        message: str,
        buttons: QMessageBox.StandardButton,
        default: QMessageBox.StandardButton,
    ) -> QMessageBox.StandardButton:
        """Record the confirmation direction and select the requested answer."""
        prompts.append(message)
        assert default == QMessageBox.StandardButton.Cancel
        return (
            QMessageBox.StandardButton.Yes
            if drop_case == "confirm"
            else QMessageBox.StandardButton.Cancel
        )

    monkeypatch.setattr(QMessageBox, "question", question)
    drop = GroupDrop(
        QPointF(position),
        Qt.DropAction.CopyAction,
        mime_data,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )

    # Act
    view.people.dropEvent(drop)
    if valid_drop:
        qtbot.waitUntil(lambda: bool(prompts) and not view.jobs)
    else:
        QApplication.processEvents()
    groups = service.people(by_face_count=True)
    faces = service.faces(person_id=target.id)

    # Assert
    assert view.people.viewport().acceptDrops()
    assert drop.isAccepted() == valid_drop
    if valid_drop:
        assert prompts == [
            f"Merge {source.name} (person ID {source.id}) into "
            f"{target.name} (person ID {target.id})?"
        ]
    else:
        assert not prompts
    if drop_case == "confirm":
        assert [(group.id, group.count) for group in groups] == [(target.id, 5)]
        assert {face.id for face in faces} == original_face_ids
        assert all(face.locked for face in faces)
        assert view.people.count() == 1
    else:
        assert groups == [target, source]
        assert len(faces) == target.count
        assert view.people.count() == 2

    # Cleanup
    view.close()


@pytest.mark.parametrize("confirm_merge", [False, True])
def test_naming_a_group_with_an_existing_name(
    qtbot: QtBot, tmp_path: Path, confirm_merge: bool
) -> None:
    """Review matching destinations inline and merge only the explicitly selected group."""
    # Arrange
    root = tmp_path / "photos"
    dataset(root, 5)
    store = Store(tmp_path / "db")
    scan(store, root, tmp_path / "cache", threading.Event())
    save_config(store, FaceConfig(minimum_faces=1))
    service = FaceService(store)
    with store.session.begin() as session:
        legacy_match = Person(hidden=True)
        session.add(legacy_match)
        session.flush()
        legacy_id = legacy_match.id
    service.index(FakeProvider(), threading.Event())
    service.cluster(0.7, threading.Event())
    target, source = service.people(by_face_count=True)
    service.rename(target.id, "Alice")
    with store.session.begin() as session:
        saved_legacy_match = session.get(Person, legacy_id)
        assert saved_legacy_match is not None
        saved_legacy_match.name = "ALICE"
    view = PeopleView(service)
    qtbot.addWidget(view)
    view.show()
    qtbot.waitUntil(lambda: view.people.count() == 2 and not view.jobs)
    view.people.setCurrentRow(1)
    view.rename()
    editor = view.people.findChild(QLineEdit)
    assert editor is not None

    # Act
    qtbot.keyClicks(editor, "  alice  ")
    qtbot.keyClick(editor, Qt.Key.Key_Return)
    conflict = view.name_conflict
    qtbot.waitUntil(lambda: conflict.isVisible() and not view.jobs)

    # Assert
    assert QApplication.activeModalWidget() is None
    assert [conflict.destination.itemText(i) for i in range(conflict.destination.count())] == [
        f"ALICE (person ID {legacy_id}, hidden)",
        f"Alice (person ID {target.id})",
    ]
    assert [card.id for card in service.people(by_face_count=True)] == [target.id, source.id]

    # Act
    conflict.destination.setCurrentIndex(conflict.destination.findData(target.id))
    button = conflict.merge_button if confirm_merge else conflict.cancel_button
    qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: not view.jobs)
    groups = service.people(by_face_count=True)
    faces = service.faces(person_id=target.id)

    # Assert
    assert not conflict.isVisible()
    if confirm_merge:
        assert [(card.id, card.name, card.count) for card in groups] == [(target.id, "Alice", 5)]
        assert len(faces) == 5 and all(face.locked for face in faces)
        assert view.people.count() == 1
    else:
        assert [(card.id, card.count) for card in groups] == [(target.id, 3), (source.id, 2)]
        assert groups[1].name == source.name
        assert view.people.count() == 2


@pytest.mark.parametrize("matching_group", [False, True])
def test_photo_viewer_shows_and_renames_hovered_face(
    qtbot: QtBot, tmp_path: Path, matching_group: bool
) -> None:
    """Highlight a rotated photo's face, show its name, and refresh it after the menu edit."""
    # Arrange
    root = tmp_path / "photos"
    dataset(root, 5)
    cache = tmp_path / "cache"
    store = Store(tmp_path / "db")
    scan(store, root, cache, threading.Event())
    save_config(store, FaceConfig(minimum_faces=1))
    service = FaceService(store)
    service.index(FakeProvider(), threading.Event())
    service.cluster(0.7, threading.Event())
    person, other_person = service.people()
    service.rename(person.id, "Alice")
    if matching_group:
        service.rename(other_person.id, "Alicia")
    photo_id = service.faces(person_id=person.id)[0].photo_id
    window = MainWindow(store, cache)
    qtbot.addWidget(window)
    window.show()
    window.open_face_photo(photo_id)
    viewer = window.viewer
    assert viewer is not None
    qtbot.waitUntil(lambda: len(viewer.face_regions) == 1)
    viewer.rotate()
    region = viewer.face_regions[0]
    point = viewer.canvas.mapFromScene(region.rect().center())
    viewport = viewer.canvas.viewport()
    global_point = viewport.mapToGlobal(point)
    outside = viewport.rect().topLeft()

    def move_pointer(position: QPoint) -> None:
        """Deliver a mouse move to the viewport under the offscreen Qt platform."""
        event = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(position),
            QPointF(viewport.mapToGlobal(position)),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(viewport, event)

    try:
        # Act
        move_pointer(point)
        QApplication.sendEvent(viewport, QHelpEvent(QEvent.Type.ToolTip, point, global_point))

        # Assert
        assert "Alice" in QToolTip.text()
        assert region.pen().style() == Qt.PenStyle.SolidLine
        assert region.pen().isCosmetic()
        assert viewport.cursor().shape() == Qt.CursorShape.PointingHandCursor

        # Act
        move_pointer(outside)

        # Assert
        assert region.pen().style() == Qt.PenStyle.NoPen
        assert viewport.cursor().shape() == Qt.CursorShape.ArrowCursor

        # Act
        QApplication.sendEvent(
            viewport, QContextMenuEvent(QContextMenuEvent.Reason.Mouse, point, global_point)
        )
        menu = viewer.findChild(QMenu)
        assert menu is not None
        qtbot.keyClick(menu, Qt.Key.Key_Down)
        qtbot.keyClick(menu, Qt.Key.Key_Return)
        qtbot.waitUntil(viewer.person_name.isVisible)

        # Assert
        assert QApplication.activeModalWidget() is None
        assert viewer.person_name.selectedText() == "Alice"

        # Act
        qtbot.keyClicks(viewer.person_name, "Alicia")
        qtbot.keyClick(viewer.person_name, Qt.Key.Key_Return)
        if matching_group:
            conflict = viewer.name_conflict
            qtbot.waitUntil(lambda: conflict.isVisible() and conflict.merge_button.isEnabled())

            # Assert
            assert QApplication.activeModalWidget() is None
            assert conflict.destination.currentData() == other_person.id
            assert viewer.face_regions[0].face.name == "Alice"

            # Act
            qtbot.mouseClick(conflict.merge_button, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(
            lambda: bool(viewer.face_regions) and viewer.face_regions[0].face.name == "Alicia"
        )
        people = service.people()

        # Assert
        expected_id = other_person.id if matching_group else person.id
        assert any(card.id == expected_id and card.name == "Alicia" for card in people)
        assert viewer.face_regions[0].face.person_id == expected_id
        assert viewer.current is not None and viewer.current.id == photo_id
        assert not viewer.person_name.isVisible()
        region = viewer.face_regions[0]
        assert viewer.canvas.itemAt(viewer.canvas.mapFromScene(region.rect().center())) is region
    finally:
        # Cleanup
        QToolTip.hideText()
        window.close()
        qtbot.waitUntil(lambda: not window.isVisible())
