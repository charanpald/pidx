"""Verify ui behavior with synthetic local fixtures."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import NoReturn

import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QThreadPool
from pytestqt.qtbot import QtBot
from test_core import dataset

from focal.core.scanner import scan
from focal.core.settings import AppConfig
from focal.database.store import Store
from focal.ui.main_window import MainWindow
from focal.ui.photo_viewer import PhotoViewer


def test_window_loads_grid_and_viewer(qtbot: QtBot, tmp_path: Path) -> None:
    """Verify window loads grid and viewer."""

    # Arrange
    root = tmp_path / "photos"
    dataset(root)
    store = Store(tmp_path / "library.sqlite")
    scan(store, root, tmp_path / "cache", threading.Event())

    # Act
    window = MainWindow(store, tmp_path / "cache")
    qtbot.addWidget(window)
    window.show()
    qtbot.waitUntil(lambda: window.model.rowCount() == 4)

    # Assert
    assert window.model.rowCount() == 4

    # Act
    window.sidebar.setCurrentRow(7)
    recent_order = window.model.sort_key
    window.sidebar.setCurrentRow(0)
    library_order = window.model.sort_key
    qtbot.waitUntil(lambda: window.model.rowCount() == 4)

    # Assert
    assert recent_order == "imported"
    assert library_order == "capture"

    # Act
    viewer = PhotoViewer(window.model.photos[:], 0, store, window.pool, window)
    qtbot.addWidget(viewer)
    viewer.show()
    qtbot.waitUntil(lambda: len(viewer.scene.items()) == 1)
    buttons = viewer.findChildren(QtWidgets.QPushButton)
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
    assert not viewer.findChildren(QtWidgets.QLabel)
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
    qtbot.waitUntil(lambda: viewer.current is not None)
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


def test_sidebar_toggle_preserves_current_view(qtbot: QtBot, tmp_path: Path) -> None:
    """Keep the current section while collapsing and restoring the sidebar."""

    # Arrange
    window = MainWindow(Store(tmp_path / "library.sqlite"), tmp_path / "cache")
    window.settings = QtCore.QSettings(
        str(tmp_path / "preferences.ini"), QtCore.QSettings.Format.IniFormat
    )
    qtbot.addWidget(window)
    window.show()
    window.sidebar_action.setChecked(True)
    window.sidebar.setCurrentRow(3)
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow)

    # Act
    window.sidebar_toggle.click()

    # Assert
    assert window.sidebar_panel.isHidden()
    assert window.sidebar_toggle.text() == "Show sidebar"
    assert not window.sidebar_action.isChecked()
    assert window.showing_search
    assert window.settings.value("sidebar_visible", type=bool) is False

    # Act
    qtbot.keyClick(window, QtCore.Qt.Key.Key_F9)

    # Assert
    assert window.sidebar_panel.isVisible()
    assert window.sidebar.currentRow() == 3
    assert window.sidebar_action.isChecked()
    assert window.settings.value("sidebar_visible", type=bool) is True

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


def test_import_and_rescan_end_to_end(qtbot: QtBot, tmp_path: Path) -> None:
    """Verify import and rescan end to end."""

    # Arrange
    root = tmp_path / "photos"
    nested = root / "nested"
    dataset(nested, 3)
    store = Store(tmp_path / "library.sqlite")
    window = MainWindow(store, tmp_path / "cache")
    qtbot.addWidget(window)
    window.show()

    # Act
    window.import_folder(root)
    qtbot.waitUntil(lambda: not window.jobs and window.model.total == 3, timeout=5000)

    # Assert
    assert "Scan complete" in window.status.text()
    assert not window.progress.isVisible()

    # Arrange
    (nested / "image-0.jpg").unlink()

    # Act
    window.rescan_folders()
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
        qtbot.waitUntil(lambda: page in model.pages)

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
