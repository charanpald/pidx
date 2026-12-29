"""Verify search ui behavior with synthetic local fixtures."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import QInputDialog, QMenu
from pytestqt.qtbot import QtBot
from sqlalchemy.orm import Session
from test_core import dataset
from test_semantic import ExploreCLIP, FakeCLIP

from focal.ai.embeddings import (
    SemanticConfig,
    SemanticCUDAUnavailable,
    load_semantic_config,
    save_semantic_config,
)
from focal.ai.semantic_search import SemanticService
from focal.core.scanner import scan
from focal.database.store import Photo, Store
from focal.services.tags import TagService
from focal.ui.explore_view import ExploreView
from focal.ui.search_view import SearchView
from focal.ui.tag_review import TagReview


@pytest.mark.parametrize("device", ["CPU", "CUDA"])
def test_search_index_filters_and_provider_reuse(qtbot: QtBot, tmp_path: Path, device: str) -> None:
    """Index, search and rebuild through one provider, including on a CPU-only runtime."""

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
        device=device,
    )
    save_semantic_config(store, config)
    providers = []
    attempts: list[str] = []
    gui_thread = threading.get_ident()

    def factory(config: SemanticConfig) -> FakeCLIP:
        """Create the injected test provider and record its worker-thread construction."""
        assert threading.get_ident() != gui_thread
        attempts.append(config.device)
        if config.device == "CUDA":
            raise SemanticCUDAUnavailable("PyTorch is a CPU-only build.")
        provider = FakeCLIP()
        providers.append(provider)
        return provider

    thumbnails = QThreadPool()
    view = SearchView(SemanticService(store), thumbnails, provider_factory=factory)
    qtbot.addWidget(view)
    view.show()
    qtbot.waitUntil(lambda: view.loaded_config and not view.jobs)

    # Act
    view.request_index()
    qtbot.waitUntil(lambda: not view.jobs, timeout=5000)

    # Assert
    assert "Index complete: 4 photos processed, 0 errors." in view.status.text()
    assert ("Used CPU" in view.status.text()) == (device == "CUDA")
    assert providers[0].images == 4

    # Arrange
    view.query.setText("beach")

    # Act
    view.execute_search()
    qtbot.waitUntil(lambda: not view.jobs and view.model.total == 4)

    # Assert
    assert "relevance estimates" in view.status.text()
    assert ("Used CPU" in view.status.text()) == (device == "CUDA")
    assert view.model.ranked_ids is not None
    assert view.model.scores[view.model.ranked_ids[0]] > 0.9

    # Act
    photo = view.model.photo_at(0)

    # Assert
    assert photo is not None

    # Arrange
    with store.session.begin() as session:
        geotagged = session.get_one(Photo, photo.id)
        geotagged.latitude, geotagged.longitude = 51.5, -0.1
    view.location.setText("51, -1, 52, 1")

    # Act
    view.execute_search()
    qtbot.waitUntil(lambda: not view.jobs and view.model.total == 1)
    current = view.model.photo_at(0)

    # Assert
    assert current is not None and current.id == photo.id

    # Arrange
    view.location.clear()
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

    # Act
    view.rebuild()
    qtbot.waitUntil(lambda: not view.jobs)
    saved = load_semantic_config(store)

    # Assert
    assert "Vector index rebuilt" in view.status.text()
    assert ("Used CPU" in view.status.text()) == (device == "CUDA")
    assert attempts == (["CUDA", "CPU"] if device == "CUDA" else ["CPU"])
    assert saved.device == device

    # Cleanup
    view.shutdown()
    thumbnails.waitForDone()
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
    view = SearchView(SemanticService(store), pool)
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
    opened_settings: list[MainWindow] = []

    def open_settings(window: MainWindow) -> None:
        """Record the invocation of Settings without opening a modal dialog."""
        opened_settings.append(window)

    monkeypatch.setattr(MainWindow, "settings_dialog", open_settings)
    window = MainWindow(Store(tmp_path / "db"), tmp_path / "cache")
    qtbot.addWidget(window)
    window.show()
    names = [window.sidebar.item(i).text() for i in range(window.sidebar.count())]
    file_menu = window.menuBar().actions()[0].menu()
    assert isinstance(file_menu, QMenu)
    settings = next(action for action in file_menu.actions() if action.text() == "&Settings…")

    # Act
    window.sidebar.setCurrentRow(names.index("Search"))

    # Assert
    assert window.showing_search and window.search_view.isVisible()

    # Act
    settings.trigger()
    qtbot.waitUntil(lambda: not window.tasks)

    # Assert
    assert "Settings" not in names
    assert opened_settings == [window]
    assert window.showing_search and window.search_view.isVisible()

    # Act
    window.sidebar.setCurrentRow(names.index("All Photos"))

    # Assert
    assert not window.showing_search and window.grid.isVisible()

    # Act / Assert
    qtbot.waitUntil(lambda: not window.search_view.jobs and not window.people_view.jobs)
    window.close()


@pytest.mark.parametrize("device", ["CPU", "CUDA"])
def test_explore_displays_ranked_photos_on_the_shared_worker(
    qtbot: QtBot, tmp_path: Path, device: str
) -> None:
    """Populate the Explore grid from saved embeddings using the Search worker's provider."""
    # Arrange
    root = tmp_path / "photos"
    dataset(root)
    store = Store(tmp_path / "db")
    scan(store, root, tmp_path / "cache", threading.Event())
    model = tmp_path / "test.safetensors"
    model.write_bytes(b"synthetic")
    config = SemanticConfig(
        enabled=True,
        checkpoint=str(model),
        license_accepted=True,
        license_note="Synthetic fixture",
        auto_tags=False,
        device=device,
    )
    save_semantic_config(store, config)
    provider = ExploreCLIP()
    service = SemanticService(store, use_faiss=False)
    service.index(provider, config, threading.Event())
    pool = QThreadPool()
    attempts: list[str] = []

    def factory(config: SemanticConfig) -> ExploreCLIP:
        """Simulate a Python runtime with a CPU-only PyTorch build."""
        attempts.append(config.device)
        if config.device == "CUDA":
            raise SemanticCUDAUnavailable("PyTorch is a CPU-only build.")
        return provider

    search = SearchView(service, pool, provider_factory=factory)
    view = ExploreView(store, pool, search.pool, search.rank_explore)
    qtbot.addWidget(search)
    qtbot.addWidget(view)

    # Act
    view.reload()
    qtbot.waitUntil(lambda: not view.jobs and view.model.total == 4)
    ranked = view.model.ranked_ids
    lead = view.model.photo_at(0)
    saved = load_semantic_config(store)

    # Assert
    assert "visual appeal and variety" in view.status.text()
    assert ranked is not None and len(ranked) == 4
    assert lead is not None and lead.id == ranked[0]
    assert provider.images == 4
    assert attempts == (["CUDA", "CPU"] if device == "CUDA" else ["CPU"])
    assert ("Explore used CPU" in view.status.text()) == (device == "CUDA")
    assert saved.device == device

    # Cleanup
    view.shutdown()
    search.shutdown()
    search.pool.waitForDone()
    pool.waitForDone()


def test_search_and_explore_while_embeddings_are_committed(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run Search and Explore from saved vectors before image indexing completes."""
    # Arrange
    root = tmp_path / "photos"
    dataset(root)
    store = Store(tmp_path / "catalog.sqlite")
    scan(store, root, tmp_path / "cache", threading.Event())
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
    reached = [threading.Event() for _ in range(2)]
    release = [threading.Event() for _ in range(2)]
    suggest = TagService.suggest

    def pause_suggestions(
        session: Session,
        photo_id: int,
        checksum: str,
        model_id: str,
        suggestions: list[tuple[str, float]],
    ) -> None:
        """Pause before the second and third vectors become visible to other sessions."""
        if photo_id in (2, 3):
            reached[photo_id - 2].set()
            if not release[photo_id - 2].wait(10):
                raise TimeoutError("Test did not release the embedding commit")
        suggest(session, photo_id, checksum, model_id, suggestions)

    monkeypatch.setattr(TagService, "suggest", staticmethod(pause_suggestions))
    pool = QThreadPool()
    view = SearchView(
        SemanticService(store, use_faiss=False),
        pool,
        provider_factory=lambda _: ExploreCLIP(),
    )
    explore = ExploreView(
        store,
        pool,
        view.pool,
        view.rank_explore,
        live_worker=lambda: view.live_pool if view.index_job else None,
    )
    view.tagsChanged.connect(explore.reload)
    qtbot.addWidget(view)
    qtbot.addWidget(explore)
    view.live_timer.setInterval(20)
    qtbot.waitUntil(lambda: view.loaded_config and not view.jobs)
    view.query.setText("beach")
    try:
        # Act
        explore.reload()
        qtbot.waitUntil(lambda: not explore.jobs and not explore.model.fetching)

        # Assert
        assert explore.model.total == 4
        assert explore.model.ranked_ids is None
        assert "Use Index library" in explore.status.text()

        # Act
        view.request_index()
        qtbot.waitUntil(reached[0].is_set)
        view.execute_search()
        explore.reload()
        qtbot.waitUntil(lambda: view.model.total == 1 and explore.model.total == 1)

        # Assert
        assert view.index_job is not None
        assert "photos indexed so far" in view.status.text()
        assert "photos indexed so far" in explore.status.text()

        # Act
        release[0].set()
        qtbot.waitUntil(reached[1].is_set)
        qtbot.waitUntil(lambda: view.model.total == 2)

        # Assert
        assert view.index_job is not None
        assert "photos indexed so far" in view.status.text()

        # Act
        release[1].set()
        qtbot.waitUntil(lambda: view.model.total == explore.model.total == 4 and not view.jobs)

        # Assert
        assert view.live_query is None
        assert "relevance estimates" in view.status.text()
        assert "photos indexed so far" not in explore.status.text()
    finally:
        # Cleanup
        for event in release:
            event.set()
        view.shutdown()
        explore.shutdown()
        qtbot.waitUntil(lambda: not view.jobs and not explore.jobs)
        view.live_pool.waitForDone()
        pool.waitForDone()
