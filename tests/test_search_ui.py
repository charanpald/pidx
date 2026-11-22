"""Verify search ui behavior with synthetic local fixtures."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import QInputDialog
from pytestqt.qtbot import QtBot
from test_core import dataset
from test_semantic import FakeCLIP

from focal.ai.embeddings import SemanticConfig, save_semantic_config
from focal.ai.semantic_search import SemanticService
from focal.core.scanner import scan
from focal.database.store import Store
from focal.services.tags import TagService
from focal.ui.search_view import SearchView
from focal.ui.tag_review import TagReview


def test_search_index_filters_and_provider_reuse(qtbot: QtBot, tmp_path: Path) -> None:
    """Verify search index filters and provider reuse."""

    # Arrange
    root = tmp_path / "photos"
    dataset(root)
    store = Store(tmp_path / "db")
    scan(store, root, tmp_path / "cache", threading.Event())
    checkpoint = tmp_path / "fixture.safetensors"
    checkpoint.write_bytes(b"synthetic")
    config = SemanticConfig(
        enabled=True,
        checkpoint=str(checkpoint),
        license_accepted=True,
        license_note="Synthetic test fixture",
        vocabulary=("Beach", "Mountain"),
        tag_threshold=0.5,
    )
    save_semantic_config(store, config)
    providers = []
    gui_thread = threading.get_ident()

    def factory(config: SemanticConfig) -> FakeCLIP:
        """Create the injected test provider and record its worker-thread construction."""
        assert threading.get_ident() != gui_thread
        provider = FakeCLIP()
        providers.append(provider)
        return provider

    thumbnails, viewer = QThreadPool(), QThreadPool()
    view = SearchView(SemanticService(store), thumbnails, viewer, provider_factory=factory)
    qtbot.addWidget(view)
    view.show()
    qtbot.waitUntil(lambda: view.loaded_config and not view.jobs)

    # Act
    view.request_index()
    qtbot.waitUntil(lambda: not view.jobs, timeout=5000)

    # Assert
    assert providers[0].images == 4

    # Arrange
    view.query.setText("beach")

    # Act
    view.execute_search()
    qtbot.waitUntil(lambda: not view.jobs and view.model.total == 4)

    # Assert
    assert "relevance estimates" in view.status.text()
    assert view.model.ranked_ids is not None
    assert view.model.scores[view.model.ranked_ids[0]] > 0.9

    # Act
    photo = view.model.photo_at(0)

    # Assert
    assert photo is not None

    # Arrange
    store.favorite(photo.id)
    view.favorites.setChecked(True)

    # Act
    view.execute_search()
    qtbot.waitUntil(lambda: not view.jobs and view.model.total == 1)
    current = view.model.photo_at(0)

    # Assert
    assert current is not None and current.id == photo.id
    assert len(providers) == 1

    # Act
    view.request_index()
    qtbot.waitUntil(lambda: not view.jobs)

    # Assert
    assert providers[0].images == 4

    # Cleanup
    view.shutdown()
    thumbnails.waitForDone()
    viewer.waitForDone()
    view.close()


def test_metadata_only_search_without_semantic_dependencies(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify metadata only search without semantic dependencies."""

    # Arrange
    import focal.ui.search_view as search_module

    monkeypatch.setattr(search_module, "missing_semantic_dependencies", lambda: ["open_clip"])
    root = tmp_path / "photos"
    dataset(root, 1)
    store = Store(tmp_path / "db")
    scan(store, root, tmp_path / "cache", threading.Event())

    # Act
    store.favorite(store.page()[0].id)
    pool = QThreadPool()
    view = SearchView(SemanticService(store), pool, pool)
    qtbot.addWidget(view)
    qtbot.waitUntil(lambda: view.loaded_config and not view.jobs)

    # Assert
    assert not view.index_button.isEnabled()

    # Arrange
    view.favorites.setChecked(True)

    # Act
    view.execute_search()
    qtbot.waitUntil(lambda: not view.jobs and view.model.total == 1)

    # Assert
    assert "no model inference" in view.status.text()

    # Arrange
    view.query.setText("beach")

    # Act
    view.execute_search()

    # Assert
    assert view.running is None
    assert "Configure and enable" in view.status.text()

    # Cleanup
    pool.waitForDone()
    view.close()


def test_tag_review_accept_remove_manual_and_albums(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify tag review accept remove manual and albums."""

    # Arrange
    root = tmp_path / "photos"
    dataset(root, 1)
    store = Store(tmp_path / "db")
    scan(store, root, tmp_path / "cache", threading.Event())
    service = SemanticService(store)

    # Act
    service.index(
        FakeCLIP(), SemanticConfig(vocabulary=("Beach",), tag_threshold=0.5), threading.Event()
    )
    tags = TagService(store)
    photo = store.page()[0]
    pool = QThreadPool()
    review = TagReview(tags, pool)
    qtbot.addWidget(review)
    review.set_photo(photo.id)
    qtbot.waitUntil(lambda: not review.jobs and review.tags.count() == 1)

    # Assert
    assert "suggested" in review.tags.item(0).text()

    # Act
    review.tags.setCurrentRow(0)
    review.review(True)
    qtbot.waitUntil(lambda: not review.jobs)

    # Assert
    assert tags.tags(photo.id)[0].status == "accepted"

    # Arrange
    answers = iter([("My trip", True), ("Summer", True)])

    # Act
    monkeypatch.setattr(QInputDialog, "getText", lambda *args, **kwargs: next(answers))
    review.add()
    qtbot.waitUntil(lambda: not review.jobs)

    # Assert
    assert next(t for t in tags.tags(photo.id) if t.name == "My trip").source == "user"

    # Arrange
    review.add_album()

    # Act
    qtbot.waitUntil(lambda: not review.jobs and review.albums.count() == 1)

    # Assert
    assert tags.albums(photo.id)[0][1] == "Summer"

    # Act / Assert
    review.albums.setCurrentRow(0)
    review.remove_album()
    qtbot.waitUntil(lambda: not review.jobs and review.albums.count() == 0)
    pool.waitForDone()
    review.close()


def test_main_search_navigation_and_settings_preserve_view(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify main search navigation and settings preserve view."""

    # Arrange
    from PySide6.QtWidgets import QMessageBox

    from focal.ui.main_window import MainWindow

    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: None)
    monkeypatch.setattr(MainWindow, "settings_dialog", lambda self: None)
    window = MainWindow(Store(tmp_path / "db"), tmp_path / "cache")
    qtbot.addWidget(window)
    window.show()
    names = [window.sidebar.item(i).text() for i in range(window.sidebar.count())]

    # Act
    window.sidebar.setCurrentRow(names.index("Search"))

    # Assert
    assert window.showing_search and window.search_view.isVisible()

    # Act
    window.sidebar.setCurrentRow(names.index("Settings"))
    qtbot.waitUntil(lambda: not window.tasks)

    # Assert
    assert window.showing_search and window.search_view.isVisible()

    # Act
    window.sidebar.setCurrentRow(names.index("All Photos"))

    # Assert
    assert not window.showing_search and window.grid.isVisible()

    # Act / Assert
    qtbot.waitUntil(lambda: not window.search_view.jobs and not window.people_view.jobs)
    window.close()


def test_viewer_clears_tag_target_while_navigating(qtbot: QtBot, tmp_path: Path) -> None:
    """Verify viewer clears tag target while navigating."""

    # Arrange
    from focal.ui.photo_viewer import PhotoViewer

    root = tmp_path / "photos"
    dataset(root, 2)
    store = Store(tmp_path / "db")

    # Act
    scan(store, root, tmp_path / "cache", threading.Event())
    pool = QThreadPool()
    pool.setMaxThreadCount(1)
    viewer = PhotoViewer(store.page(), 0, store, pool)
    qtbot.addWidget(viewer)
    viewer.show()
    qtbot.waitUntil(lambda: viewer.current is not None)

    # Assert
    assert viewer.current is not None

    # Act
    previous = viewer.current.id

    # Assert
    assert viewer.tag_review.photo_id == previous

    # Act
    viewer.navigate(1)

    # Assert
    assert viewer.tag_review.photo_id is None
    assert not viewer.tag_review.isEnabled()

    # Act
    qtbot.waitUntil(lambda: viewer.current is not None and viewer.current.id != previous)

    # Assert
    assert viewer.current is not None
    assert viewer.tag_review.photo_id == viewer.current.id
    assert viewer.tag_review.isEnabled()

    # Act / Assert
    qtbot.waitUntil(lambda: not viewer.jobs and not viewer.tag_review.jobs)
    viewer.close()
    pool.waitForDone()
