"""Verify automatic face and object indexing and the persistent pause control."""

import threading
from collections.abc import Callable
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings
from pytestqt.qtbot import QtBot
from sqlalchemy.orm import Session
from test_core import dataset
from test_faces import FakeProvider
from test_semantic import ExploreCLIP, FakeCLIP

from focal.ai.embeddings import EmbeddingProvider, SemanticConfig, save_semantic_config
from focal.ai.faces import FaceProvider, FaceService
from focal.ai.models import FaceConfig, save_config
from focal.ai.semantic_search import SemanticService
from focal.core.job_journal import JobJournal
from focal.core.scanner import scan
from focal.core.settings import AppConfig
from focal.database.store import Store
from focal.services.tags import TagService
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
        parent: main_window.MainWindow,
    ) -> main_window.SearchView:
        """Construct the real widget with a deterministic offline text/image provider."""
        return search_factory(service, pool, parent, provider_factory=lambda c: FakeCLIP())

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
    window.pause_ai.trigger()
    qtbot.waitUntil(
        lambda: window.people_view.running is None and window.search_view.index_job is None
    )
    queued = {row.kind: row.id for row in journal.queued_ai()}

    # Assert
    assert set(queued) == {"faces", "semantic_index"}
    assert window.face_progress.isHidden()
    assert window.object_progress.isHidden()
    assert window.pause_ai.text() == "Resume AI indexing"
    assert not window.people_view.job_controls()[1]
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
    restarted.pause_ai.trigger()
    qtbot.waitUntil(lambda: not restarted.ai_recovering and not restarted.busy(), timeout=5000)
    completed = {row.kind: row.id for row in journal.history() if row.state == "complete"}

    # Assert
    assert restarted.pause_ai.text() == "Pause AI indexing"
    assert completed == queued

    # Cleanup
    restarted.close()
    qtbot.waitUntil(lambda: not restarted.isVisible())


def test_explore_indexes_and_refreshes_during_the_shared_pass(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Start indexing from Explore and refresh after both early and later commits."""
    # Arrange
    store = Store(tmp_path / "catalog.sqlite")
    cache = tmp_path / "cache"
    checkpoint = tmp_path / "synthetic.safetensors"
    checkpoint.touch()
    save_semantic_config(
        store,
        SemanticConfig(
            enabled=True,
            checkpoint=str(checkpoint),
            license_accepted=True,
            license_note="Synthetic fixture",
            auto_tags=False,
        ),
    )
    search_factory = main_window.SearchView
    reached = [threading.Event() for _ in range(2)]
    release = [threading.Event() for _ in range(2)]
    suggest = TagService.suggest

    def search(
        service: SemanticService, pool: main_window.QThreadPool, parent: main_window.MainWindow
    ) -> main_window.SearchView:
        """Construct Search and its shared worker with a synthetic paired encoder."""
        return search_factory(service, pool, parent, provider_factory=lambda _: ExploreCLIP())

    def pause_suggestions(
        session: Session,
        photo_id: int,
        checksum: str,
        model_id: str,
        suggestions: list[tuple[str, float]],
    ) -> None:
        """Pause the second and third commits so Explore can display saved vectors mid-pass."""
        if photo_id in (2, 3):
            reached[photo_id - 2].set()
            if not release[photo_id - 2].wait(10):
                raise TimeoutError("Test did not release the embedding commit")
        suggest(session, photo_id, checksum, model_id, suggestions)

    def settings(organization: str, application: str) -> QSettings:
        """Keep application preferences isolated from other tests and the desktop profile."""
        return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)

    monkeypatch.setattr(main_window, "QSettings", settings)
    monkeypatch.setattr(main_window, "SearchView", search)
    monkeypatch.setattr(TagService, "suggest", staticmethod(pause_suggestions))
    window = main_window.MainWindow(store, cache, AppConfig(monitoring=False))
    qtbot.addWidget(window)
    window.explore_index_refresh.setInterval(20)
    window.show()
    qtbot.waitUntil(lambda: not window.ai_recovering and not window.busy())
    root = tmp_path / "photos"
    dataset(root)
    scan(store, root, cache, threading.Event())
    explore = window.explore_view
    window.section("Explore")
    qtbot.waitUntil(lambda: not explore.jobs and explore.index_button.isEnabled())

    try:
        # Act
        explore.index_button.click()
        qtbot.waitUntil(lambda: reached[0].is_set() and explore.model.total == 1)

        # Assert
        assert window.search_view.index_job is not None
        assert not explore.index_button.isEnabled()
        assert "Indexing photos" in explore.index_status.text()
        assert "photos indexed so far" in explore.status.text()

        # Act
        release[0].set()
        qtbot.waitUntil(lambda: reached[1].is_set() and explore.model.total == 2)

        # Assert
        assert window.search_view.index_job is not None
        assert "photos indexed so far" in explore.status.text()

        # Act
        release[1].set()
        qtbot.waitUntil(lambda: explore.model.total == 4 and not window.busy())

        # Assert
        assert explore.index_button.isEnabled()
        assert not explore.index_status.text()
        assert "photos indexed so far" not in explore.status.text()
    finally:
        # Cleanup
        for event in release:
            event.set()
        window.close()
        qtbot.waitUntil(lambda: not window.isVisible())
