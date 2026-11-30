"""Verify people ui behavior with synthetic local fixtures."""

from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLineEdit
from pytestqt.qtbot import QtBot
from sqlalchemy import inspect
from test_core import dataset
from test_faces import FakeProvider

from focal.ai.faces import FaceService
from focal.ai.models import FaceConfig, save_config
from focal.core.scanner import scan
from focal.database.store import Face, Photo, Store
from focal.ui.face_settings import FaceSettings
from focal.ui.index_progress import IndexProgress
from focal.ui.main_window import MainWindow
from focal.ui.people_view import PeopleView
from focal.ui.photo_viewer import PhotoViewer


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
    assert not view.index_button.isEnabled()

    # Arrange
    view.config_ready(replace(FaceConfig(minimum_faces=1), enabled=True))
    progress = IndexProgress("Face indexing")
    qtbot.addWidget(progress)
    view.indexingStarted.connect(progress.track)

    # Act
    view.start_index()
    shown_during_work = progress.isVisible()
    qtbot.waitUntil(lambda: view.running is None and view.people.count() == 2, timeout=5000)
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

    # Arrange
    face_id = view.faces.item(0).data(Qt.ItemDataRole.UserRole)
    view.faces.item(0).setSelected(True)
    view.confirm()
    qtbot.waitUntil(
        lambda: any("Confirmed" in view.faces.item(i).text() for i in range(view.faces.count()))
    )
    qtbot.waitUntil(lambda: not view.jobs)
    position = view.people.visualItemRect(view.people.item(0)).center()

    # Act
    qtbot.mouseClick(view.people.viewport(), Qt.MouseButton.LeftButton, pos=position)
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
    qtbot.mouseClick(view.people.viewport(), Qt.MouseButton.LeftButton, pos=position)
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
    qtbot.waitUntil(lambda: len(view.people_records) == 2 and view.faces.count() == 4)
    face_ids = [view.faces.item(i).data(Qt.ItemDataRole.UserRole) for i in range(4)]

    # Assert
    assert large.count > small.count
    assert [(card.id, card.count) for card in view.people_records] == [(small.id, 4), (large.id, 3)]
    assert face_ids[:2] == [newer.id, older.id]

    # Cleanup
    view.close()
    view.pool.waitForDone()


def test_people_photos_filter_and_viewer(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
    person = service.people()[0]
    window = MainWindow(store, tmp_path / "cache")
    qtbot.addWidget(window)
    window.show()

    # Act
    window.sidebar.setCurrentRow(2)
    qtbot.waitUntil(lambda: window.people_view.people.count() == 2)

    # Assert
    assert window.showing_people

    # Arrange
    opened: list[tuple[int, int, int]] = []

    def inspect_viewer(viewer: PhotoViewer) -> int:
        """Wait for the original image and record its identity and scene dimensions."""
        qtbot.waitUntil(lambda: viewer.current is not None)
        photo = viewer.current
        assert photo is not None
        opened.append((photo.id, int(viewer.scene.width()), int(viewer.scene.height())))
        return 0

    monkeypatch.setattr(PhotoViewer, "exec", inspect_viewer)
    faces = window.people_view.faces
    qtbot.waitUntil(lambda: faces.count() == 2)
    expected_id = service.faces(person_id=person.id)[1].photo_id
    expected = next(photo for photo in store.page() if photo.id == expected_id)
    position = faces.visualItemRect(faces.item(1)).center()

    # Act
    qtbot.mouseClick(faces.viewport(), Qt.MouseButton.LeftButton, pos=position)

    # Assert
    assert not opened

    # Act
    qtbot.mouseDClick(faces.viewport(), Qt.MouseButton.LeftButton, pos=position)

    # Assert
    assert opened == [(expected.id, expected.width, expected.height)]

    # Act
    window.browse_person(person.id, person.name)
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
    assert not view.index_button.isEnabled()
    assert "unavailable" in view.status.text()
    # Existing catalog corrections and pure-local regrouping do not require inference packages.
    assert view.regroup_button.isEnabled()

    # Act
    view.start_index()

    # Assert
    assert view.running is None

    # Act / Assert
    qtbot.waitUntil(lambda: not view.jobs)
    view.close()
