"""Verify the File menu statistics against a synthetic library catalog."""

import threading
from pathlib import Path

from PySide6.QtCore import QLocale
from PySide6.QtWidgets import QLabel, QMenu
from pytestqt.qtbot import QtBot
from sqlalchemy import select
from test_core import dataset

from focal.core.scanner import scan
from focal.core.settings import AppConfig
from focal.database.store import Photo, Store
from focal.services.library import LibraryService, LibraryStatistics
from focal.ui.library_statistics import LibraryStatisticsDialog
from focal.ui.main_window import MainWindow


def test_empty_library_statistics(tmp_path: Path) -> None:
    """Return zero counts and size from a newly initialized catalog."""
    # Arrange
    service = LibraryService(Store(tmp_path / "catalog"))

    # Act
    statistics = service.statistics()

    # Assert
    assert statistics == LibraryStatistics(0, 0, 0, 0, 0, 0, 0, 0)


def test_library_statistics_menu(qtbot: QtBot, tmp_path: Path) -> None:
    """Report available media, saved organization, and distinct missing and Trash totals."""
    # Arrange
    root, cache = tmp_path / "library", tmp_path / "cache"
    dataset(root, count=6)
    store = Store(tmp_path / "catalog")
    scan(store, root, cache, threading.Event())
    with store.session.begin() as session:
        photos = session.scalars(select(Photo).order_by(Photo.id)).all()
        photos[0].favorite = True
        photos[1].is_video = True
        photos[2].missing = photos[2].favorite = True
        photos[3].trashed = photos[3].favorite = True
        photos[4].missing = photos[4].trashed = True
        photos[5].trashed = photos[5].trash_emptied = True
        indexed_bytes = photos[0].size + photos[1].size
    service = LibraryService(store)
    service.create_album("Empty album")
    window = MainWindow(store, cache, AppConfig(monitoring=False))
    qtbot.addWidget(window)
    window.show()
    file_menu = next(
        menu for menu in window.menuBar().findChildren(QMenu) if menu.title() == "&File"
    )
    action = next(
        action for action in file_menu.actions() if action.text() == "&Library Statistics…"
    )

    # Act
    action.trigger()
    dialog = window.findChild(LibraryStatisticsDialog)
    assert dialog is not None
    qtbot.waitUntil(dialog.details.isVisible)

    # Assert
    assert dialog.isVisible()
    assert dialog.windowTitle() == "Library Statistics"
    assert dialog.form.rowCount() == 8
    values: list[str] = []
    for row in range(dialog.form.rowCount()):
        item = dialog.form.itemAt(row, dialog.form.ItemRole.FieldRole)
        assert item is not None
        field = item.widget()
        assert isinstance(field, QLabel)
        values.append(field.text())
    assert values == ["1", "1", "1", QLocale().formattedDataSize(indexed_bytes), "1", "1", "1", "2"]

    # Cleanup
    dialog.reject()
    window.close()
    qtbot.waitUntil(lambda: not window.isVisible())
