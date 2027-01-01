"""Verify ui behavior with synthetic local fixtures."""

from __future__ import annotations

import threading
from collections.abc import Callable
from functools import partial
from operator import contains
from pathlib import Path
from typing import NoReturn

import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QThreadPool
from PySide6.QtDBus import QDBusConnection
from pytestqt.qtbot import QtBot
from test_core import dataset

from focal.core import scanner
from focal.core.scanner import scan
from focal.core.settings import AppConfig
from focal.database.store import Store
from focal.ui import desktop_files
from focal.ui.main_window import MainWindow
from focal.ui.photo_properties import PhotoProperties
from focal.ui.photo_viewer import PhotoViewer
from focal.ui.settings_view import SettingsDialog


def test_window_loads_grid_and_viewer(qtbot: QtBot, tmp_path: Path) -> None:
    """Verify window loads grid and viewer."""

    # Arrange
    root = tmp_path / "photos"
    dataset(root)
    store = Store(tmp_path / "library.sqlite")
    scan(store, root, tmp_path / "cache", threading.Event())
    menu_actions: list[str] = []

    def record_actions() -> None:
        """Capture the native gallery menu actions and close the popup."""
        menu = QtWidgets.QApplication.activePopupWidget()
        if isinstance(menu, QtWidgets.QMenu):
            menu_actions.extend(action.text() for action in menu.actions())
            menu.close()

    # Act
    window = MainWindow(store, tmp_path / "cache")
    qtbot.addWidget(window)
    window.show()
    qtbot.waitUntil(lambda: window.model.rowCount() == 4)
    sections = [window.sidebar.item(row).text() for row in range(window.sidebar.count())]

    # Assert
    assert window.model.rowCount() == 4
    assert sections[0] == "All Photos"
    assert sections[-2:] == ["Duplicates", "Trash"]

    # Act
    qtbot.waitUntil(lambda: window.model.photo_at(0) is not None)
    thumbnail = window.model.photo_at(0)
    index = window.model.index(0)
    tooltip = window.model.data(index, QtCore.Qt.ItemDataRole.ToolTipRole)
    QtCore.QTimer.singleShot(0, record_actions)
    window.context_menu(window.grid.visualRect(index).center())
    search_labels = window.search_view.filters_group.findChildren(QtWidgets.QLabel)

    # Assert
    assert thumbnail is not None and tooltip == thumbnail.path
    assert menu_actions == [
        "Toggle favorite",
        "Add to album…",
        "Caption…",
        "Recognized text…",
        "Mark as document",
        "Exclude from Documents",
        "Move to catalog Trash…",
    ]
    assert any(label.text() == "Caption contains" for label in search_labels)
    assert any(label.text() == "Recognized text contains" for label in search_labels)
    assert all("rating" not in label.text().casefold() for label in search_labels)

    # Act
    window.sidebar.setCurrentRow(sections.index("Recently Added"))
    recent_order = window.model.sort_key
    window.sidebar.setCurrentRow(0)
    library_order = window.model.sort_key
    qtbot.waitUntil(lambda: window.model.rowCount() == 4)

    # Assert
    assert recent_order == "imported"
    assert library_order == "capture"

    # Act
    qtbot.waitUntil(lambda: window.model.photo_at(0) is not None)
    viewer = PhotoViewer(window.model.photos[:], 0, store, window.pool, window)
    qtbot.addWidget(viewer)
    viewer.show()
    qtbot.waitUntil(lambda: len(viewer.scene.items()) == 1)
    buttons = viewer.toolbar_bar.findChildren(QtWidgets.QPushButton)
    next(button for button in buttons if button.text() == "Rotate view").click()
    viewer.favorite_button.click()
    qtbot.waitUntil(lambda: bool(store.page(favorites=True)))
    qtbot.waitUntil(lambda: not viewer.jobs)

    # Assert
    assert viewer.canvas.transform().m11() == pytest.approx(0, abs=1e-10)
    assert viewer.canvas.transform().m12() > 0
    assert [button.text() for button in buttons] == [
        "Previous",
        "Next",
        "Fit",
        "1:1",
        "Rotate view",
        "Full screen",
        "Favorite",
    ]
    assert len(store.page(favorites=True)) == 1
    assert not any(label.isVisible() for label in viewer.findChildren(QtWidgets.QLabel))
    assert not viewer.findChildren(QtWidgets.QTabWidget)

    # Cleanup
    viewer.close()
    qtbot.waitUntil(lambda: window.pool.activeThreadCount() == 0)
    window.close()


def test_viewer_fullscreen_controls(qtbot: QtBot, tmp_path: Path) -> None:
    """Open in the main window, handle fullscreen, and restore the selected thumbnail."""

    # Arrange
    root = tmp_path / "photos"
    dataset(root)
    store = Store(tmp_path / "library.sqlite")
    cache = tmp_path / "cache"
    scan(store, root, cache, threading.Event())
    window = MainWindow(store, cache, AppConfig(monitoring=False))
    qtbot.addWidget(window)
    window.show()
    qtbot.waitUntil(lambda: window.model.total == 4)
    thumbnail = window.model.index(1)
    window.grid.setCurrentIndex(thumbnail)
    window.grid.setFocus()
    windowed_size = window.size()
    screen_size = window.screen().geometry().size()

    # Act
    qtbot.keyClick(window.grid, QtCore.Qt.Key.Key_Return)
    viewer = window.viewer
    assert viewer is not None
    qtbot.waitUntil(lambda: viewer.face_status is not None and viewer.face_status.isVisible())
    viewer.fullscreen_button.click()
    qtbot.waitUntil(lambda: window.isFullScreen() and window.size() == screen_size)

    # Assert
    assert viewer.window() is window
    assert not viewer.isWindow()
    assert not window.grid.isVisible()
    assert viewer.fullscreen_button.text() == "Exit full screen"

    # Act
    qtbot.keyClick(viewer.canvas, QtCore.Qt.Key.Key_Escape)
    qtbot.waitUntil(lambda: not window.isFullScreen() and window.size() == windowed_size)

    # Assert
    assert viewer.isVisible()
    assert viewer.fullscreen_button.text() == "Full screen"

    # Act
    viewer.favorite_button.click()
    qtbot.waitUntil(lambda: bool(viewer.favorite_changes))
    qtbot.keyClick(viewer.canvas, QtCore.Qt.Key.Key_F11)
    qtbot.waitUntil(window.isFullScreen)
    viewer.back_button.click()
    qtbot.waitUntil(lambda: not window.isFullScreen() and not window.retired_viewers)
    updated = window.model.photo_at(1)

    # Assert
    assert window.viewer is None
    assert window.grid.isVisible()
    assert window.grid.currentIndex() == thumbnail
    assert updated is not None and updated.favorite

    # Cleanup
    window.close()
    qtbot.waitUntil(lambda: not window.isVisible())


def test_open_photo_context_menu_without_face_service(qtbot: QtBot, tmp_path: Path) -> None:
    """Show file details and EXIF and reuse favorite controls without face indexing."""
    # Arrange
    root = tmp_path / "photos"
    dataset(root, 1)
    store = Store(tmp_path / "library.sqlite")
    scan(store, root, tmp_path / "cache", threading.Event())
    photo = store.page()[0]
    original = Path(photo.path).read_bytes()
    viewer = PhotoViewer([photo], 0, store, QThreadPool())
    qtbot.addWidget(viewer)
    viewer.show()
    qtbot.waitUntil(lambda: viewer.current is not None)
    viewport = viewer.canvas.viewport()
    point = viewport.rect().center()

    # Act
    QtWidgets.QApplication.sendEvent(
        viewport,
        QtGui.QContextMenuEvent(
            QtGui.QContextMenuEvent.Reason.Mouse, point, viewport.mapToGlobal(point)
        ),
    )
    menu = viewer.findChild(QtWidgets.QMenu)

    # Assert
    assert menu is not None and menu.isVisible()
    actions = {action.text(): action for action in menu.actions() if not action.isSeparator()}
    assert set(actions) == {
        "Add favorite",
        "Copy file path",
        "File properties…",
        "Open in external editor…",
        "Open in file manager",
        "Fit",
        "1:1",
        "Rotate view",
        "Full screen",
    }

    # Act
    menu.close()
    actions["File properties…"].trigger()
    properties = viewer.findChild(PhotoProperties)

    # Assert
    assert properties is not None and properties.isVisible()
    assert any(label.text() == photo.path for label in properties.findChildren(QtWidgets.QLabel))
    metadata = properties.findChild(QtWidgets.QPlainTextEdit)
    assert metadata is not None and metadata.isReadOnly()
    assert "DateTimeOriginal: 2024:04:12 10:20:30" in metadata.toPlainText()
    assert Path(photo.path).read_bytes() == original

    # Act
    properties.close()
    viewer.photo_menu(point)
    menu = next(menu for menu in viewer.findChildren(QtWidgets.QMenu) if menu.isVisible())
    qtbot.keyClick(menu, QtCore.Qt.Key.Key_Down)
    qtbot.keyClick(menu, QtCore.Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: not viewer.jobs)
    favorites = store.page(favorites=True)

    # Assert
    assert [favorite.id for favorite in favorites] == [photo.id]
    assert viewer.favorite_button.accessibleName() == "Remove favorite"

    # Cleanup
    viewer.close()


def test_external_photo_menu_falls_back_when_portal_is_unavailable(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pass the selected photo to a chosen executable and its folder to the file manager."""
    # Arrange
    root = tmp_path / "photos with spaces"
    dataset(root, 1)
    store = Store(tmp_path / "library.sqlite")
    scan(store, root, tmp_path / "cache", threading.Event())
    photo = store.page()[0]
    viewer = PhotoViewer([photo], 0, store, QThreadPool())
    qtbot.addWidget(viewer)
    viewer.show()
    qtbot.waitUntil(lambda: viewer.current is not None)
    launches: list[tuple[str, list[str]]] = []
    folders: list[QtCore.QUrl] = []
    executable = str(tmp_path / "test editor")

    def disconnected_bus() -> QDBusConnection:
        """Simulate a desktop with no portal connection."""
        return QDBusConnection("unused-pidx-test-bus")

    def choose_file(parent: QtWidgets.QWidget, title: str) -> tuple[str, str]:
        """Simulate choosing an executable without opening a native chooser."""
        return executable, ""

    def start_editor(program: str, arguments: list[str]) -> tuple[bool, int]:
        """Record the process request without opening an editor."""
        launches.append((program, arguments))
        return True, 1

    def open_folder(url: QtCore.QUrl) -> bool:
        """Record the file manager request without opening the folder."""
        folders.append(url)
        return True

    monkeypatch.setattr(desktop_files.QDBusConnection, "sessionBus", disconnected_bus)
    monkeypatch.setattr(desktop_files.QFileDialog, "getOpenFileName", choose_file)
    monkeypatch.setattr(desktop_files.QProcess, "startDetached", start_editor)
    monkeypatch.setattr(desktop_files.QDesktopServices, "openUrl", open_folder)

    # Act
    viewer.photo_menu(viewer.canvas.viewport().rect().center())
    menu = viewer.findChild(QtWidgets.QMenu)
    assert menu is not None
    actions = {action.text(): action for action in menu.actions()}
    menu.close()
    actions["Open in external editor…"].trigger()
    actions["Open in file manager"].trigger()

    # Assert
    assert launches == [(executable, [photo.path])]
    assert folders == [QtCore.QUrl.fromLocalFile(str(root))]

    # Cleanup
    viewer.close()


def test_appearance_setting_applies_and_reopens(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Save dark mode through Settings and use its palette when opening pidx again."""
    # Arrange
    preferences_path = str(tmp_path / "preferences.ini")

    def settings(organization: str, application: str) -> QtCore.QSettings:
        """Provide an isolated preference store for each window."""
        return QtCore.QSettings(preferences_path, QtCore.QSettings.Format.IniFormat)

    selections: list[str] = []

    def save_dark(dialog: SettingsDialog) -> int:
        """Choose Dark through the Appearance tab and wait for the normal save."""
        dialog.show()
        qtbot.waitUntil(lambda: not dialog.jobs)
        index = next(
            i for i in range(dialog.tabs.count()) if dialog.tabs.tabText(i) == "Appearance"
        )
        dialog.tabs.setCurrentIndex(index)
        selections.extend(dialog.theme.itemText(i) for i in range(dialog.theme.count()))
        dialog.theme.setCurrentText("Dark")
        dialog.accept()
        qtbot.waitUntil(lambda: dialog.result() == QtWidgets.QDialog.DialogCode.Accepted)
        return dialog.result()

    monkeypatch.setattr("focal.ui.main_window.QSettings", settings)
    monkeypatch.setattr(SettingsDialog, "exec", save_dark)
    store = Store(tmp_path / "library.sqlite")
    cache = tmp_path / "cache"
    window = MainWindow(store, cache, AppConfig(monitoring=False))
    qtbot.addWidget(window)
    window.show()

    # Act
    window.settings_dialog()
    window.settings.sync()
    saved_theme = settings("focal", "focal").value("theme")

    # Assert
    assert selections == ["System", "Light", "Dark"]
    assert saved_theme == "Dark"
    assert window.palette().color(QtGui.QPalette.ColorRole.Window) == QtGui.QColor("#141615")

    # Act
    window.close()
    qtbot.waitUntil(lambda: not window.isVisible())
    reopened = MainWindow(store, cache, AppConfig(monitoring=False))
    qtbot.addWidget(reopened)
    reopened.show()

    # Assert
    assert reopened.palette().color(QtGui.QPalette.ColorRole.Window) == QtGui.QColor("#141615")

    # Cleanup
    reopened.close()
    qtbot.waitUntil(lambda: not reopened.isVisible())


def test_sidebar_toggle_preserves_current_view(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Navigate with the compact picker and synchronize the optional sidebar and shortcuts."""

    # Arrange
    preferences = QtCore.QSettings(
        str(tmp_path / "preferences.ini"), QtCore.QSettings.Format.IniFormat
    )

    def settings(organization: str, application: str) -> QtCore.QSettings:
        """Provide fresh preferences to verify the compact layout is the default."""
        return preferences

    monkeypatch.setattr("focal.ui.main_window.QSettings", settings)
    window = MainWindow(Store(tmp_path / "library.sqlite"), tmp_path / "cache")
    qtbot.addWidget(window)
    window.show()
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow)
    view_menu = window.menuBar().actions()[1].menu()
    file_menu = window.menuBar().actions()[0].menu()

    # Act
    window.section_picker.setFocus()
    qtbot.keyClick(window.section_picker, QtCore.Qt.Key.Key_Down)

    # Assert
    assert isinstance(view_menu, QtWidgets.QMenu) and window.sidebar_action in view_menu.actions()
    assert isinstance(file_menu, QtWidgets.QMenu) and window.pause_ai in file_menu.actions()
    assert window.sidebar_panel.isHidden()
    assert window.section_picker.isVisible() and window.section_picker.hasFocus()
    assert window.section_picker.count() == window.sidebar.count()
    assert window.section_picker.accessibleName() == "Library section"
    assert (
        window.section_picker.currentText()
        == window.sidebar.currentItem().text()
        == "Recently Added"
    )
    assert window.model.sort_key == "imported"
    assert not window.sidebar_action.isChecked()

    # Act
    qtbot.keyClick(window, QtCore.Qt.Key.Key_3, QtCore.Qt.KeyboardModifier.AltModifier)
    qtbot.waitUntil(window.search_view.isVisible)
    compact_width = window.search_view.width()

    # Assert
    assert window.showing_search
    assert window.section_picker.currentText() == "Search"

    # Act
    qtbot.keyClick(window, QtCore.Qt.Key.Key_F9)
    qtbot.waitUntil(lambda: window.search_view.width() < compact_width)

    # Assert
    assert window.sidebar_panel.isVisible()
    assert window.section_picker.isHidden() and window.sidebar.hasFocus()
    assert window.sidebar.currentItem().text() == "Search"
    assert window.sidebar_action.isChecked()
    assert window.settings.value("sidebar_visible", type=bool) is True

    # Act
    window.sidebar.setCurrentItem(
        window.sidebar.findItems("Videos", QtCore.Qt.MatchFlag.MatchExactly)[0]
    )
    window.sidebar_action.trigger()

    # Assert
    assert window.sidebar_panel.isHidden() and window.section_picker.hasFocus()
    assert window.section_picker.currentText() == "Videos"
    assert window.search_transcripts_button.isVisible()
    assert window.settings.value("sidebar_visible", type=bool) is False

    # Cleanup
    qtbot.waitUntil(lambda: not window.tasks and window.pool.activeThreadCount() == 0)
    window.close()


def test_paging_and_stale_refresh(qtbot: QtBot, tmp_path: Path) -> None:
    """Verify paging and stale refresh."""

    # Arrange
    from focal.ui.photo_grid import PhotoModel

    store = Store(tmp_path / "db")
    pool = QThreadPool()
    model = PhotoModel(store, pool)
    model.refresh()
    model.refresh()

    # Act
    qtbot.waitUntil(lambda: not model.fetching)

    # Assert
    assert model.rowCount() == 0
    assert model.total == 0

    # Cleanup
    pool.waitForDone()


def test_worker_error_and_prestart_cancellation(qtbot: QtBot) -> None:
    """Verify worker error and prestart cancellation."""

    # Arrange
    from focal.core.jobs import Job

    pool = QThreadPool()

    def fail(cancel: threading.Event, progress: Callable[[str], None]) -> NoReturn:
        """Raise a deterministic operation error for failure and recovery assertions."""
        raise ValueError("synthetic failure")

    failed = Job(fail)

    # Act
    with qtbot.waitSignal(failed.signals.error, timeout=3000) as signal:
        pool.start(failed)

    # Assert
    assert "synthetic failure" in signal.args[0]

    # Arrange
    invoked = []
    cancelled = Job(lambda cancel, progress: invoked.append(True))
    cancelled.cancel.set()

    # Act
    with qtbot.waitSignal(cancelled.signals.finished, timeout=3000):
        pool.start(cancelled)

    # Assert
    assert not invoked

    # Cleanup
    pool.waitForDone()


def test_import_refreshes_sidebar_views_before_scan_finishes(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Show committed photos in the active sidebar view while later files are still indexing."""
    # Arrange
    root = tmp_path / "photos"
    dataset(root, 3)
    reached = [threading.Event(), threading.Event()]
    release = [threading.Event(), threading.Event()]
    inspect_image = scanner.inspect_image

    def inspect_with_pauses(path: Path, cache: Path) -> dict[str, object]:
        """Pause the second and third decodes and give every photo a local GPS position."""
        if path.name in ("image-1.jpg", "image-2.jpg"):
            index = int(path.stem[-1]) - 1
            reached[index].set()
            if not release[index].wait(10):
                raise TimeoutError("Test did not release the scanner")
        values = inspect_image(path, cache)
        values.update(latitude=51.50853, longitude=-0.12574)
        return values

    monkeypatch.setattr(scanner, "inspect_image", inspect_with_pauses)
    window = MainWindow(
        Store(tmp_path / "catalog.sqlite"), tmp_path / "cache", AppConfig(monitoring=False)
    )
    qtbot.addWidget(window)
    window.show()
    window.import_refresh.setInterval(150)
    names = [window.sidebar.item(row).text() for row in range(window.sidebar.count())]
    window.sidebar.setCurrentRow(names.index("Recently Added"))

    try:
        # Act
        window.import_folder(root)
        qtbot.waitUntil(reached[0].is_set)
        qtbot.waitUntil(lambda: window.model.total == 1)

        # Assert
        assert window.jobs and window.progress.isVisible()
        assert window.gallery_title.text() == "Recently Added"

        # Act
        window.sidebar.setCurrentRow(names.index("Places"))
        qtbot.waitUntil(lambda: window.places_view.model.total == 1)
        release[0].set()
        qtbot.waitUntil(reached[1].is_set)
        locations = window.places_view.locations
        qtbot.waitUntil(
            lambda: (
                (item := locations.topLevelItem(0)) is not None
                and item.text(0) == "All geotagged photos (2)"
                and window.places_view.model.total == 2
            )
        )

        # Assert
        assert window.jobs and window.extra_section == "Places"

        # Act
        release[1].set()
        qtbot.waitUntil(lambda: not window.jobs and window.places_view.model.total == 3)

        # Assert
        assert not window.import_refresh.isActive()
    finally:
        # Cleanup
        for event in release:
            event.set()
        window.close()
        qtbot.waitUntil(lambda: not window.isVisible())


def test_removing_last_watch_cancels_scan_and_stale_work(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Remove a root during decoding and ensure stale requests cannot restore it."""
    # Arrange
    root = tmp_path / "photos"
    dataset(root, 3)
    store = Store(tmp_path / "library.sqlite")
    cache = tmp_path / "cache"
    reached, release = threading.Event(), threading.Event()
    inspect_image = scanner.inspect_image

    def inspect_with_pause(path: Path, cache: Path) -> dict[str, object]:
        """Hold the second photo at a cancellable scan boundary."""
        if path.name == "image-1.jpg":
            reached.set()
            if not release.wait(10):
                raise TimeoutError("Test did not release the scanner")
        return inspect_image(path, cache)

    def settings(organization: str, application: str) -> QtCore.QSettings:
        """Write the automatic indexing pause to an isolated settings file."""
        return QtCore.QSettings(str(tmp_path / "settings.ini"), QtCore.QSettings.Format.IniFormat)

    monkeypatch.setattr(scanner, "inspect_image", inspect_with_pause)
    monkeypatch.setattr("focal.ui.main_window.QSettings", settings)
    window = MainWindow(store, cache)
    qtbot.addWidget(window)
    dialog = SettingsDialog(store, cache, window.busy, window.set_maintenance, window)
    qtbot.addWidget(dialog)
    dialog.folderRemoved.connect(window.folder_removed)
    window.show()

    try:
        # Act
        window.import_folder(root)
        qtbot.waitUntil(reached.is_set)
        dialog.reload()
        qtbot.waitUntil(lambda: dialog.folders.count() == 1)
        dialog.folders.setCurrentRow(0)
        with qtbot.waitSignal(dialog.folderRemoved):
            dialog.remove_folder()
        release.set()
        qtbot.waitUntil(lambda: not window.jobs and not window.tasks)
        window.import_folder(root, saved=True)
        qtbot.waitUntil(lambda: not window.jobs and not window.tasks)
        rows = window.journal.history()

        # Assert
        assert store.folders() == []
        assert {row.state for row in rows if row.kind == "scan"} == {"cancelled"}
        assert store.count() == 1
        assert (root / "image-2.jpg").is_file()
        assert not window.monitor.periodic.isActive()
        assert not window.monitor.watcher.directories()
        assert window.pause_ai.text() == "Resume AI indexing"
    finally:
        # Cleanup
        release.set()
        dialog.close()
        window.close()
        qtbot.waitUntil(lambda: not window.isVisible())


def test_add_folder_from_favorites_shows_imported_photos(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Show the imported photos even when the folder picker opens from a filtered gallery."""
    # Arrange
    root = tmp_path / "photos"
    dataset(root, 3)
    window = MainWindow(
        Store(tmp_path / "library.sqlite"), tmp_path / "cache", AppConfig(monitoring=False)
    )
    qtbot.addWidget(window)
    window.show()
    names = [window.sidebar.item(row).text() for row in range(window.sidebar.count())]
    window.sidebar.setCurrentRow(names.index("Favorites"))

    def choose_directory(parent: QtWidgets.QWidget, caption: str) -> str:
        """Return the generated photo folder without opening a native dialog."""
        return str(root)

    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", choose_directory)
    file_menu = window.menuBar().actions()[0].menu()
    assert isinstance(file_menu, QtWidgets.QMenu)
    add_folder = next(
        action
        for action in file_menu.actions()
        if action.shortcut() == QtGui.QKeySequence("Ctrl+O")
    )

    try:
        # Act
        add_folder.trigger()
        qtbot.waitUntil(
            lambda: "Scan complete" in window.status.text() and not window.model.fetching
        )

        # Assert
        assert window.gallery_title.text() == "All Photos"
        assert window.grid.isVisible()
        assert window.model.rowCount() == 3
    finally:
        # Cleanup
        window.close()
        qtbot.waitUntil(lambda: not window.isVisible())


def test_import_and_rescan_end_to_end(qtbot: QtBot, tmp_path: Path) -> None:
    """Verify import and rescan end to end."""

    # Arrange
    root = tmp_path / "photos"
    nested = root / "nested"
    dataset(nested, 3)
    store = Store(tmp_path / "library.sqlite")
    window = MainWindow(store, tmp_path / "cache", AppConfig(monitoring=False))
    qtbot.addWidget(window)
    window.show()
    file_menu = window.menuBar().actions()[0].menu()
    assert isinstance(file_menu, QtWidgets.QMenu)
    rescan = next(action for action in file_menu.actions() if action.text() == "&Rescan folders")

    # Act
    window.import_folder(root)
    qtbot.waitUntil(lambda: not window.jobs and window.model.total == 3, timeout=5000)

    # Assert
    assert "Scan complete" in window.status.text()
    assert not window.progress.isVisible()

    # Arrange
    (nested / "image-0.jpg").unlink()

    # Act
    rescan.trigger()
    qtbot.waitUntil(lambda: window.model.total == 2, timeout=5000)

    # Assert
    assert store.count() == 2

    # Act / Assert
    qtbot.waitUntil(
        lambda: not window.jobs and not window.tasks and window.pool.activeThreadCount() == 0
    )
    window.close()


def test_virtual_model_bounds_metadata_cache(qtbot: QtBot, tmp_path: Path) -> None:
    """Verify virtual model bounds metadata cache."""

    # Arrange
    from focal.database.store import Photo
    from focal.ui.photo_grid import MAX_PAGES, PAGE_SIZE, PhotoModel

    store = Store(tmp_path / "db")
    with store.session.begin() as session:
        session.add_all(
            [
                Photo(
                    path=f"/synthetic/{i}.jpg",
                    folder="/synthetic",
                    filename=f"{i:05}.jpg",
                    size=1,
                    mtime_ns=1,
                    width=1,
                    height=1,
                    checksum=str(i),
                    thumbnail="/missing",
                )
                for i in range(2200)
            ]
        )
    pool = QThreadPool()
    model = PhotoModel(store, pool)
    model.refresh()

    # Act
    qtbot.waitUntil(lambda: not model.fetching)

    # Assert
    assert model.rowCount() == 2200

    # Act
    for page in range(11):
        model.photo_at(page * PAGE_SIZE)
        qtbot.waitUntil(partial(contains, model.pages, page))

    # Assert
    assert len(model.pages) == MAX_PAGES
    assert len(model.photos) <= PAGE_SIZE * MAX_PAGES
    assert 0 not in model.pages
    assert model.photo_at(0) is None

    # Arrange
    qtbot.waitUntil(lambda: 0 in model.pages)

    # Act
    current = model.photo_at(0)

    # Assert
    assert current is not None and current.id == 1

    # Cleanup
    pool.waitForDone()


def test_viewer_navigates_beyond_first_page(qtbot: QtBot, tmp_path: Path) -> None:
    """Verify viewer navigates beyond first page."""

    # Arrange
    root = tmp_path / "photos"
    dataset(root, 202)
    store = Store(tmp_path / "db")

    # Act
    scan(store, root, tmp_path / "cache", threading.Event())
    pool = QThreadPool()
    pool.setMaxThreadCount(1)
    viewer = PhotoViewer(
        [], 199, store, pool, browse=dict(query="", favorites=False, sort="filename")
    )
    qtbot.addWidget(viewer)
    viewer.show()
    qtbot.waitUntil(lambda: viewer.current is not None)

    # Assert
    assert viewer.total == 202
    assert viewer.current is not None

    # Arrange
    previous = viewer.current.id

    # Act
    viewer.navigate(1)
    qtbot.waitUntil(lambda: viewer.current is not None and viewer.current.id != previous)

    # Assert
    assert viewer.position == 200

    # Act / Assert
    viewer.navigate(2)
    qtbot.waitUntil(lambda: viewer.current is not None and viewer.position == 0)
    viewer.close()
    pool.waitForDone()


def test_supported_formats_decode_with_orientation(
    qapp: QtWidgets.QApplication, tmp_path: Path
) -> None:
    """Verify supported formats decode with orientation."""

    # Arrange
    from PIL import Image

    from focal.core.images import decode_image

    # Act / Assert
    # Assert
    for extension in ("jpg", "png", "webp", "tiff"):
        path = tmp_path / f"photo.{extension}"
        Image.new("RGB", (70, 40), "green").save(path)
        image = decode_image(path)
        assert (image.width(), image.height()) == (70, 40)


def test_pillow_decoder_fallback(
    qapp: QtWidgets.QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Pillow decodes an oriented original when the native Qt plugin is unavailable."""

    # Arrange
    from PIL import Image
    from PySide6.QtCore import QSize
    from PySide6.QtGui import QImage

    import focal.core.images as images

    class MissingPlugin:
        """Simulate an unavailable Qt image plugin to exercise Pillow fallback."""

        def __init__(self, path: Path) -> None:
            """Accept the source path while deliberately simulating a missing Qt decoder."""
            pass

        def setAutoTransform(self, value: bool) -> None:
            """Ignore orientation preferences in the deliberately unavailable decoder."""
            pass

        def size(self) -> QtCore.QSize:
            """Return unknown dimensions to simulate an unavailable native decoder."""
            return QSize(0, 0)

        def read(self) -> QtGui.QImage:
            """Load the requested records or image data outside the GUI thread."""
            return QImage()

    monkeypatch.setattr(images, "QImageReader", MissingPlugin)
    path = tmp_path / "rotated.tiff"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (70, 40)).save(path, exif=exif)

    # Act
    decoded = images.decode_image(path)

    # Assert
    assert (decoded.width(), decoded.height()) == (40, 70)
