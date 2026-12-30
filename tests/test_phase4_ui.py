"""Verify phase4 ui behavior with synthetic local fixtures."""

from __future__ import annotations

import threading
from dataclasses import replace
from functools import partial
from operator import not_
from pathlib import Path
from typing import NoReturn

import pytest
from PIL import Image
from PySide6.QtCore import QItemSelectionModel, Qt, QThreadPool
from PySide6.QtWidgets import QDialog, QInputDialog, QLabel, QMessageBox, QWidget
from pytestqt.qtbot import QtBot
from test_core import dataset

from focal.core.job_journal import JobJournal
from focal.core.monitor import LibraryMonitor
from focal.core.scanner import scan
from focal.core.search import SearchFilters
from focal.core.settings import AppConfig, load_app_config, save_app_config
from focal.database.store import Photo, Store
from focal.services.library import LibraryService
from focal.ui.collections_view import CollectionsView, ComparePhotos
from focal.ui.main_window import MainWindow
from focal.ui.photo_grid import PhotoModel
from focal.ui.settings_view import SettingsDialog


def test_all_phase_four_sections_are_enabled_and_browse(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify all phase four sections are enabled and browse."""

    # Arrange
    root, cache = tmp_path / "photos", tmp_path / "cache"
    dataset(root, 2)
    store = Store(tmp_path / "db")
    scan(store, root, cache, threading.Event())
    cfg = AppConfig(monitoring=False)
    save_app_config(store, cfg)
    library = LibraryService(store)
    library.assign_album([store.page()[0].id], library.create_album("Holiday"))
    errors = []

    # Act
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: errors.append(args[-1]))
    monkeypatch.setattr("focal.ui.search_view.missing_semantic_dependencies", lambda: ["torch"])
    window = MainWindow(store, cache, cfg)
    qtbot.addWidget(window)
    window.show()
    names = [window.sidebar.item(i).text() for i in range(window.sidebar.count())]

    # Assert
    for name in ("Timeline", "Albums", "Places", "Duplicates", "Trash", "Explore"):
        index = names.index(name)
        assert window.sidebar.item(index).flags() & Qt.ItemFlag.ItemIsEnabled
        window.sidebar.setCurrentRow(index)
        view = window.extra_views[name]
        assert view.isVisible() and not window.grid.isVisible()
        qtbot.waitUntil(partial(not_, view.jobs))
        if name == "Explore":
            explore = window.explore_view
            qtbot.waitUntil(explore.settings_button.isEnabled)
            assert "Enable a local semantic model" in explore.status.text()
            assert "Missing: torch" in explore.index_status.text()
            assert not explore.index_button.isEnabled()
        if name == "Timeline":
            assert window.timeline_view.days
        if name == "Albums":
            qtbot.waitUntil(lambda: window.collections["Albums"].model.total > 0)

    # Act
    window.sidebar.setCurrentRow(names.index("All Photos"))

    # Assert
    assert window.grid.isVisible()
    assert not errors

    # Act / Assert
    window.close()
    qtbot.waitUntil(lambda: not window.isVisible(), timeout=5000)


def test_explore_requires_embeddings_to_filter_catalog_photos(qtbot: QtBot, tmp_path: Path) -> None:
    """Keep unclassified photos out of Explore while retaining ordinary library browsing."""
    # Arrange
    root, cache = tmp_path / "photos", tmp_path / "cache"
    dataset(root, 4)
    store = Store(tmp_path / "library.sqlite")
    scan(store, root, cache, threading.Event())
    trashed, missing, *available = store.page()
    LibraryService(store).trash([trashed.id])
    Path(missing.path).unlink()
    scan(store, root, cache, threading.Event())
    window = MainWindow(store, cache, AppConfig(monitoring=False))
    qtbot.addWidget(window)
    window.show()
    names = [window.sidebar.item(row).text() for row in range(window.sidebar.count())]
    explore = window.explore_view

    try:
        # Act
        window.sidebar.setCurrentRow(names.index("Explore"))
        qtbot.waitUntil(lambda: not explore.jobs and not explore.model.fetching)

        # Assert
        assert explore.grid.isVisible()
        assert explore.model.ranked_ids == ()
        assert explore.model.total == 0
        assert "Enable a local semantic model" in explore.status.text()

        # Act
        window.sidebar.setCurrentRow(names.index("All Photos"))
        qtbot.waitUntil(lambda: not window.model.fetching and window.model.total == len(available))

        # Assert
        assert [photo.id for photo in window.model.photos] == [photo.id for photo in available]
    finally:
        # Cleanup
        window.close()
        qtbot.waitUntil(lambda: not window.isVisible())


def test_timeline_tree_filters_day_sections(qtbot: QtBot, tmp_path: Path) -> None:
    """Browse a month by capture day and open the clicked photo in the scoped viewer."""
    # Arrange
    root, cache = tmp_path / "photos", tmp_path / "cache"
    dataset(root, 4)
    store = Store(tmp_path / "db")
    scan(store, root, cache, threading.Event())
    with store.session.begin() as session:
        for photo, date in zip(
            session.query(Photo).order_by(Photo.id),
            ("2025:04:12", "2025:04:10", "2025:03:15", "2024:01:01"),
            strict=True,
        ):
            photo.capture = date + " 12:00:00"
    window = MainWindow(store, cache, AppConfig(monitoring=False))
    qtbot.addWidget(window)
    window.show()
    timeline = window.timeline_view

    # Act
    window.sidebar.setCurrentItem(
        window.sidebar.findItems("Timeline", Qt.MatchFlag.MatchExactly)[0]
    )
    qtbot.waitUntil(lambda: len(timeline.days) == 4)

    # Assert
    assert timeline.tree.topLevelItemCount() == 3
    year = timeline.tree.topLevelItem(1)
    assert year is not None
    assert year.text(0) == "2025"
    assert year.isExpanded()
    assert year.childCount() == 2
    april = year.child(0)
    assert april is not None
    assert april.data(0, Qt.ItemDataRole.UserRole) == "2025:04"

    # Act
    timeline.tree.setCurrentItem(april)
    qtbot.waitUntil(lambda: len(timeline.days) == 2)

    # Assert
    content = timeline.photo_scroll.widget()
    assert content is not None
    sections = content.findChildren(QLabel)
    assert len(sections) == 2
    assert "12" in sections[0].text()
    assert "10" in sections[1].text()
    assert [model.photos[0].capture[:10] for _, model in timeline.days] == [
        "2025:04:12",
        "2025:04:10",
    ]

    # Arrange
    grid, model = timeline.days[1]
    position = grid.visualRect(model.index(0)).center()

    # Act
    qtbot.mouseClick(grid.viewport(), Qt.MouseButton.LeftButton, pos=position)
    qtbot.mouseDClick(grid.viewport(), Qt.MouseButton.LeftButton, pos=position)

    viewer = window.viewer
    assert viewer is not None
    qtbot.waitUntil(lambda: viewer.current is not None)

    # Assert
    assert viewer.position == 1 and viewer.total == 2
    assert viewer.current is not None and viewer.current.capture.startswith("2025:04:10")

    # Act
    viewer.navigate(-1)
    qtbot.waitUntil(lambda: not viewer.decode_jobs)

    # Assert
    assert viewer.position == 0 and viewer.total == 2
    assert viewer.current is not None and viewer.current.capture.startswith("2025:04:12")

    # Act
    viewer.back_button.click()

    # Assert
    assert timeline.isVisible()
    assert timeline.tree.currentItem() is april

    # Cleanup
    window.close()
    qtbot.waitUntil(lambda: not window.isVisible())


def test_album_ui_rename_membership_trash_and_restore(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify album ui rename membership trash and restore."""

    # Arrange
    root, cache = tmp_path / "photos", tmp_path / "cache"
    dataset(root, 2)
    store = Store(tmp_path / "db")
    scan(store, root, cache, threading.Event())
    pool = QThreadPool()
    library = LibraryService(store)
    album = library.create_album("Old")
    library.assign_album([p.id for p in store.page()], album)
    view = CollectionsView("Albums", store, pool, pool)
    qtbot.addWidget(view)
    view.show()
    view.reload()
    qtbot.waitUntil(lambda: not view.jobs and view.model.total == 2)
    monkeypatch.setattr(QInputDialog, "getText", lambda *args, **kwargs: ("New", True))
    view.rename_album()
    qtbot.waitUntil(
        lambda: not view.jobs and view.current is not None and view.current.title == "New"
    )
    view.grid.selectionModel().select(view.model.index(0), QItemSelectionModel.SelectionFlag.Select)
    view.remove_membership()
    qtbot.waitUntil(lambda: not view.jobs and view.model.total == 1)
    view.grid.selectionModel().select(view.model.index(0), QItemSelectionModel.SelectionFlag.Select)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    view.trash()
    qtbot.waitUntil(lambda: not view.jobs and view.model.total == 0)
    trash = CollectionsView("Trash", store, pool, pool)
    qtbot.addWidget(trash)
    trash.reload()
    qtbot.waitUntil(lambda: not trash.jobs and trash.model.total == 1)
    trash.grid.selectionModel().select(
        trash.model.index(0), QItemSelectionModel.SelectionFlag.Select
    )

    # Act
    trash.restore()
    qtbot.waitUntil(lambda: not trash.jobs and trash.model.total == 0)

    # Assert
    assert store.count() == 2

    # Cleanup
    pool.waitForDone()


def test_settings_save_controls_without_blocking_gui(qtbot: QtBot, tmp_path: Path) -> None:
    """Verify settings save controls without blocking gui."""

    # Arrange
    store = Store(tmp_path / "db")
    dialog = SettingsDialog(store, tmp_path / "cache", lambda: False, lambda active: None)
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitUntil(lambda: not dialog.jobs)
    dialog.monitor.setChecked(False)
    dialog.workers.setValue(2)
    dialog.scan_workers.setValue(2)
    dialog.distance.setValue(7)
    dialog.cache_mb.setValue(24)
    dialog.cache_path.setText(str(tmp_path / "new-cache"))

    # Act
    dialog.accept()
    qtbot.waitUntil(lambda: not dialog.isVisible())

    # Assert
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert not dialog.jobs

    # Act
    cfg = load_app_config(store)

    # Assert
    assert not cfg.monitoring and cfg.workers == 2 and cfg.scan_workers == 2
    assert cfg.similar_distance == 7 and cfg.cache_mb == 24
    assert cfg.cache_path == str(tmp_path / "new-cache")


@pytest.mark.parametrize("confirmed", [False, True])
def test_settings_clear_all_photos(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, confirmed: bool
) -> None:
    """Clear the catalog through Settings only after confirmation and preserve original bytes."""

    # Arrange
    root, cache = tmp_path / "photos", tmp_path / "cache"
    dataset(root, 2)
    originals = {path: path.read_bytes() for path in root.iterdir()}
    store = Store(tmp_path / "db")
    scan(store, root, cache, threading.Event())
    photos = store.page()
    library = LibraryService(store)
    library.trash([photos[0].id])
    library.favorite([photos[1].id])
    maintenance: list[bool] = []
    warnings: list[tuple[str, QMessageBox.StandardButton]] = []

    def warning(
        parent: QWidget,
        title: str,
        message: str,
        buttons: QMessageBox.StandardButton,
        default: QMessageBox.StandardButton,
    ) -> QMessageBox.StandardButton:
        """Record the confirmation text and simulate the selected button."""
        warnings.append((message, default))
        return QMessageBox.StandardButton.Yes if confirmed else default

    monkeypatch.setattr(QMessageBox, "warning", warning)
    dialog = SettingsDialog(store, cache, lambda: False, maintenance.append)
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.tabs.setCurrentIndex(1)
    qtbot.waitUntil(lambda: not dialog.jobs)

    # Act
    qtbot.mouseClick(dialog.clear_photos_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: not dialog.jobs)

    # Assert
    assert len(warnings) == 1
    assert "active library will be empty" in warnings[0][0]
    assert warnings[0][1] == QMessageBox.StandardButton.Cancel
    assert store.count() == (0 if confirmed else 1)
    assert store.count(filters=SearchFilters(in_trash=True)) == (2 if confirmed else 1)
    assert maintenance == ([True, False] if confirmed else [])
    assert {path: path.read_bytes() for path in root.iterdir()} == originals

    # Act
    library.trash([photos[1].id], False)

    # Assert
    assert store.count(favorites=True) == 1


def test_monitor_debounces_real_folder_events_and_reconciles(qtbot: QtBot, tmp_path: Path) -> None:
    """Verify monitor debounces real folder events and reconciles."""

    # Arrange
    root = tmp_path / "photos"
    root.mkdir()
    pool = QThreadPool()
    monitor = LibraryMonitor(pool)
    cfg = replace(AppConfig(), debounce_ms=100)
    events: list[str] = []
    monitor.changed.connect(events.append)

    # Act
    monitor.configure([str(root)], cfg, [root / "cache"])
    qtbot.waitUntil(lambda: not monitor.jobs)
    nested = root / "nested"
    nested.mkdir()
    Image.new("RGB", (8, 8)).save(nested / "new.jpg")
    qtbot.waitUntil(lambda: bool(events), timeout=3000)

    # Assert
    assert events == [str(root)]

    # Arrange
    events.clear()
    monitor.directory_changed(str(nested))
    monitor.directory_changed(str(nested))

    # Act
    monitor.directory_changed(str(nested))
    qtbot.waitUntil(lambda: bool(events))

    # Assert
    assert events == [str(root)]

    # Arrange
    events.clear()

    # Act
    monitor.directory_changed(str(root / "cache"))

    # Assert
    assert not monitor.pending

    # Act
    monitor.reconcile()

    # Assert
    assert events == [str(root)]

    # Arrange
    monitor.stop()
    events.clear()
    monitor.reconcile()
    monitor.directory_changed(str(root))

    # Act
    monitor.flush()

    # Assert
    assert not events

    # Cleanup
    pool.waitForDone()


def test_queued_scan_recovered_and_changes_monitored(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify queued scan recovered and changes monitored."""

    # Arrange
    root, cache = tmp_path / "photos", tmp_path / "cache"
    dataset(root, 1)
    store = Store(tmp_path / "db")
    cfg = AppConfig(debounce_ms=100)
    save_app_config(store, cfg)
    journal = JobJournal(store)
    jid = journal.enqueue("scan", str(root), {}, register_folder=True)
    journal.update(jid, state="running")
    errors = []

    # Act
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: errors.append(args[-1]))
    window = MainWindow(store, cache, cfg)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitUntil(lambda: not window.jobs and store.count() == 1, timeout=5000)
    qtbot.waitUntil(
        lambda: not window.monitor.jobs and str(root) in window.monitor.watcher.directories()
    )
    Image.new("RGB", (10, 10), "red").save(root / "new.jpg")
    qtbot.waitUntil(lambda: store.count() == 2, timeout=5000)
    qtbot.waitUntil(lambda: not window.jobs and not window.tasks)

    # Assert
    assert any(row.id == jid and row.state == "complete" for row in journal.history())
    assert not errors

    # Act / Assert
    window.close()
    qtbot.waitUntil(lambda: not window.isVisible(), timeout=5000)


def test_batch_selection_resolves_unloaded_pages(qtbot: QtBot, tmp_path: Path) -> None:
    """Verify batch selection resolves unloaded pages."""

    # Arrange
    from focal.database.store import Photo

    store = Store(tmp_path / "db")
    with store.session.begin() as session:
        session.add_all(
            [
                Photo(
                    path=f"/p/{i:04}.jpg",
                    folder="/p",
                    filename=f"{i:04}.jpg",
                    size=1,
                    mtime_ns=1,
                    width=1,
                    height=1,
                    checksum=str(i),
                    thumbnail="/missing",
                )
                for i in range(450)
            ]
        )
    pool = QThreadPool()
    model = PhotoModel(store, pool)
    model.sort_key = "filename"
    model.refresh()
    qtbot.waitUntil(lambda: not model.fetching)
    snapshot = model.selection([0, 205, 449])
    # Browse state is a snapshot, so changing UI filters cannot change the action target.
    model.query = "no match"

    # Act
    ids = model.resolve_selection(snapshot)

    # Assert
    assert ids == [1, 206, 450]

    # Act
    LibraryService(store).favorite(ids)

    # Assert
    assert {photo.id for photo in store.page(favorites=True)} == set(ids)

    # Cleanup
    pool.waitForDone()


def test_comparison_fit_and_close(qtbot: QtBot, tmp_path: Path) -> None:
    """Verify comparison regenerates evicted thumbnails and resizes its previews."""

    # Arrange
    root, cache = tmp_path / "photos", tmp_path / "cache"
    dataset(root, 2)
    store = Store(tmp_path / "db")
    scan(store, root, cache, threading.Event())
    pool = QThreadPool()
    photos = store.page()

    # Act
    # Cached files may have been evicted; comparison regenerates them in workers.
    Path(photos[0].thumbnail).unlink()
    compare = ComparePhotos(photos, pool)
    qtbot.addWidget(compare)
    compare.show()
    qtbot.waitUntil(lambda: not compare.jobs)
    from focal.ui.collections_view import ComparisonPreview

    previews = compare.findChildren(ComparisonPreview)

    # Assert
    assert len(previews) == 2 and all(not image.pixmap.isNull() for image in previews)

    # Act
    compare.resize(600, 400)

    # Assert
    assert compare.grab().width() >= 600

    # Cleanup
    compare.reject()
    pool.waitForDone()


def test_failed_thumbnail_icons_stay_bounded(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify failed thumbnail icons stay bounded."""

    # Arrange
    import focal.ui.photo_grid as grid

    root = tmp_path / "photos"
    dataset(root, 4)
    store = Store(tmp_path / "db")
    scan(store, root, tmp_path / "cache", threading.Event())
    monkeypatch.setattr(grid, "MAX_ICONS", 2)

    def fail(photo: Photo) -> NoReturn:
        """Raise a deterministic operation error for failure and recovery assertions."""
        raise OSError("synthetic missing original")

    monkeypatch.setattr(grid, "load_thumbnail", fail)
    pool = QThreadPool()
    model = PhotoModel(store, pool)

    # Act
    for row, photo in enumerate(store.page()):
        model.load_thumbnail(photo, row)
        qtbot.waitUntil(lambda: not model.jobs)

    # Assert
    assert len(model.icons) == 2
    assert not model.loading

    # Cleanup
    pool.waitForDone()


def test_restore_all_after_readding_trashed_folder(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep Trash status on rescan and recover a cleared library through the Trash view."""
    # Arrange
    root, cache = tmp_path / "photos", tmp_path / "cache"
    dataset(root, 3)
    store = Store(tmp_path / "library.sqlite")
    scan(store, root, cache, threading.Event())
    photo_id = store.page()[0].id
    library = LibraryService(store)
    library.favorite([photo_id])
    library.trash_all()
    window = MainWindow(store, cache, AppConfig(monitoring=False))
    qtbot.addWidget(window)
    window.show()
    names = [window.sidebar.item(row).text() for row in range(window.sidebar.count())]
    trash = window.collections["Trash"]
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)

    try:
        # Act
        window.add_photo_folder(root)
        qtbot.waitUntil(lambda: "Scan complete" in window.status.text())
        window.sidebar.setCurrentRow(names.index("Trash"))
        qtbot.waitUntil(lambda: not trash.jobs and trash.model.total == 3)

        # Assert
        assert store.count() == 0

        # Act
        trash.buttons[1].click()
        qtbot.waitUntil(lambda: not trash.jobs and trash.model.total == 0)
        window.sidebar.setCurrentRow(names.index("All Photos"))
        qtbot.waitUntil(lambda: window.model.total == 3 and not window.model.fetching)

        # Assert
        assert [photo.id for photo in store.page(favorites=True)] == [photo_id]
        assert len(list(root.glob("*.jpg"))) == 3
    finally:
        # Cleanup
        window.close()
        qtbot.waitUntil(lambda: not window.isVisible())


@pytest.mark.parametrize("regenerate_thumbnail", [False, True])
def test_empty_catalog_trash_keeps_originals_and_edits(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, regenerate_thumbnail: bool
) -> None:
    """Re-add emptied originals from an empty gallery while preserving ordinary Trash and edits."""
    # Arrange
    root, cache = tmp_path / "photos", tmp_path / "cache"
    dataset(root, 3)
    store = Store(tmp_path / "library.sqlite")
    scan(store, root, cache, threading.Event())
    retired, visible, other = store.page()
    library = LibraryService(store)
    library.favorite([retired.id])
    library.trash([retired.id, other.id])
    Path(other.path).unlink()
    scan(store, root, cache, threading.Event())
    window = MainWindow(store, cache, AppConfig(monitoring=False))
    qtbot.addWidget(window)
    window.show()
    names = [window.sidebar.item(row).text() for row in range(window.sidebar.count())]
    trash = window.collections["Trash"]
    empty_button = next(button for button in trash.buttons if button.text() == "Empty Trash…")
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Cancel)

    try:
        # Act
        window.sidebar.setCurrentRow(names.index("Trash"))
        qtbot.waitUntil(lambda: empty_button.isEnabled() and trash.model.total == 2)
        empty_button.click()

        # Assert
        assert store.count(filters=SearchFilters(in_trash=True)) == 2

        # Arrange
        monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)

        # Act
        empty_button.click()
        qtbot.waitUntil(lambda: not trash.jobs and trash.model.total == 0)
        library.restore_all()
        library.trash([retired.id], False)
        scan(store, root, cache, threading.Event())

        # Assert
        assert store.count(filters=SearchFilters(in_trash=True)) == 0
        assert [photo.id for photo in store.page()] == [visible.id]
        assert Path(retired.path).is_file()
        with store.session() as session:
            record = session.get(Photo, retired.id)
            assert record is not None and record.favorite

        # Arrange
        library.trash([visible.id])
        if regenerate_thumbnail:
            Path(retired.thumbnail).unlink()

        # Act
        window.sidebar.setCurrentRow(names.index("All Photos"))
        qtbot.waitUntil(lambda: not window.model.fetching)

        # Assert
        assert window.model.total == 0
        assert window.empty.isVisible()

        # Act
        if not regenerate_thumbnail:
            window.import_folder(root, saved=True)
        window.add_photo_folder(root)
        qtbot.waitUntil(lambda: window.model.total == 1 and not window.active_folders)

        # Assert
        assert window.grid.isVisible()
        assert [photo.id for photo in store.page(favorites=True)] == [retired.id]
        assert [photo.id for photo in store.page(filters=SearchFilters(in_trash=True))] == [
            visible.id
        ]
        assert Path(retired.thumbnail).is_file()
    finally:
        # Cleanup
        window.close()
        qtbot.waitUntil(lambda: not window.isVisible())
