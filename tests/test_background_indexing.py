"""Verify automatic face and object indexing and the persistent pause control."""

import threading
from collections.abc import Callable
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings
from pytestqt.qtbot import QtBot
from test_faces import FakeProvider
from test_semantic import FakeCLIP

from focal.ai.embeddings import EmbeddingProvider, SemanticConfig, save_semantic_config
from focal.ai.faces import FaceProvider, FaceService
from focal.ai.models import FaceConfig, save_config
from focal.ai.semantic_search import SemanticService
from focal.core.job_journal import JobJournal
from focal.core.settings import AppConfig
from focal.database.store import Store
from focal.ui import main_window


def test_indexing_starts_automatically_and_resumes_after_restart(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run both background jobs, pause durably, and recover the same job IDs on resume."""
    # Arrange
    store = Store(tmp_path / "catalog.sqlite")
    journal = JobJournal(store)
    settings_path = tmp_path / "settings.ini"
    model = tmp_path / "test.onnx"
    checkpoint = tmp_path / "test.safetensors"
    model.write_bytes(b"synthetic")
    checkpoint.write_bytes(b"synthetic")
    save_config(
        store,
        FaceConfig(
            enabled=True,
            detector=str(model),
            recognizer=str(model),
            license_accepted=True,
            license_note="Synthetic fixture",
        ),
    )
    save_semantic_config(
        store,
        SemanticConfig(
            enabled=True,
            checkpoint=str(checkpoint),
            license_accepted=True,
            license_note="Synthetic fixture",
        ),
    )
    face_started = threading.Event()
    object_started = threading.Event()
    face_factory = main_window.PeopleView
    search_factory = main_window.SearchView

    def settings(organization: str, application: str) -> QSettings:
        """Store pause state in the test directory instead of the desktop profile."""
        return QSettings(str(settings_path), QSettings.Format.IniFormat)

    def people(service: FaceService, parent: main_window.MainWindow) -> main_window.PeopleView:
        """Construct the real widget with a deterministic offline face provider."""
        return face_factory(service, parent, provider_factory=lambda config: FakeProvider())

    def search(
        service: SemanticService,
        pool: main_window.QThreadPool,
        viewer_pool: main_window.QThreadPool,
        parent: main_window.MainWindow,
    ) -> main_window.SearchView:
        """Construct the real widget with a deterministic offline text/image provider."""
        return search_factory(
            service, pool, viewer_pool, parent, provider_factory=lambda c: FakeCLIP()
        )

    def index_faces(
        service: FaceService,
        provider: FaceProvider,
        cancel: threading.Event,
        progress: Callable[[str], None],
        *,
        photo_progress: Callable[[str, int, int], None],
    ) -> tuple[int, int]:
        """Wait at a synthetic inference checkpoint until the first face pass pauses."""
        if not face_started.is_set():
            photo_progress("Checking photos", 2, 5)
            face_started.set()
            cancel.wait(5)
        return 0, 0

    def index_objects(
        service: SemanticService,
        provider: EmbeddingProvider,
        config: SemanticConfig,
        cancel: threading.Event,
        progress: Callable[[str], None],
        *,
        photo_progress: Callable[[str, int, int], None],
    ) -> tuple[int, int]:
        """Wait at a synthetic inference checkpoint until the first object pass pauses."""
        if not object_started.is_set():
            photo_progress("Checking photos", 3, 8)
            object_started.set()
            cancel.wait(5)
        return 0, 0

    monkeypatch.setattr(main_window, "QSettings", settings)
    monkeypatch.setattr(main_window, "PeopleView", people)
    monkeypatch.setattr(main_window, "SearchView", search)
    monkeypatch.setattr(FaceService, "index", index_faces)
    monkeypatch.setattr(SemanticService, "index", index_objects)
    config = AppConfig(monitoring=False)
    window = main_window.MainWindow(store, tmp_path / "cache", config)
    qtbot.addWidget(window)

    # Act
    window.show()
    qtbot.waitUntil(lambda: face_started.is_set() and object_started.is_set())
    qtbot.waitUntil(
        lambda: window.face_progress.bar.value() == 2 and window.object_progress.bar.value() == 3
    )

    # Assert
    assert window.face_progress.isVisible()
    assert window.face_progress.bar.maximum() == 5
    assert window.object_progress.isVisible()
    assert window.object_progress.bar.maximum() == 8

    # Act
    window.pause_ai.click()
    qtbot.waitUntil(
        lambda: window.people_view.running is None and window.search_view.index_job is None
    )
    queued = {row.kind: row.id for row in journal.queued_ai()}

    # Assert
    assert set(queued) == {"faces", "semantic_index"}
    assert window.face_progress.isHidden()
    assert window.object_progress.isHidden()
    assert window.pause_ai.text() == "Resume AI indexing"
    assert not window.people_view.index_button.isEnabled()
    assert not window.search_view.index_button.isEnabled()
    assert window.search_view.search_button.isEnabled()

    # Act
    window.close()
    qtbot.waitUntil(lambda: not window.isVisible())
    restarted = main_window.MainWindow(store, tmp_path / "cache", config)
    qtbot.addWidget(restarted)
    restarted.show()
    qtbot.waitUntil(lambda: not restarted.ai_recovering)
    paused_rows = {row.kind: row.id for row in journal.queued_ai()}

    # Assert
    assert restarted.pause_ai.text() == "Resume AI indexing"
    assert paused_rows == queued
    assert restarted.people_view.running is None
    assert restarted.search_view.index_job is None

    # Act
    restarted.pause_ai.click()
    qtbot.waitUntil(lambda: not restarted.ai_recovering and not restarted.busy(), timeout=5000)
    completed = {row.kind: row.id for row in journal.history() if row.state == "complete"}

    # Assert
    assert restarted.pause_ai.text() == "Pause AI indexing"
    assert completed == queued

    # Cleanup
    restarted.close()
    qtbot.waitUntil(lambda: not restarted.isVisible())
