"""Verify photo grid layout behavior with synthetic local fixtures."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from PySide6.QtCore import Qt
from pytestqt.qtbot import QtBot

from focal.core.scanner import scan
from focal.database.store import Store
from focal.ui.main_window import MainWindow


@pytest.mark.parametrize("thumbnail_size", [80, 160, 256])
def test_startup_thumbnails_show_complete_images(
    qtbot: QtBot, tmp_path: Path, thumbnail_size: int
) -> None:
    """Verify caption-free tiles show whole thumbnails and expose accessible names."""

    # Arrange
    photos = tmp_path / "photos"
    photos.mkdir()
    for name, size in [("square", (400, 400)), ("portrait", (300, 600)), ("landscape", (600, 300))]:
        image = Image.new("RGB", size, "red")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, size[1] // 3, size[0], 2 * size[1] // 3), fill="green")
        draw.rectangle((0, 2 * size[1] // 3, size[0], size[1]), fill="blue")
        image.save(photos / f"{name}.png")
    store = Store(tmp_path / "db")

    # Act
    scan(store, photos, tmp_path / "cache", threading.Event())
    window = MainWindow(store, tmp_path / "cache")
    qtbot.addWidget(window)
    window.grid.resize_thumbnails(thumbnail_size)
    window.show()
    qtbot.waitUntil(lambda: window.model.total == 3 and len(window.model.icons) == 3)
    qtbot.waitUntil(lambda: not window.model.jobs)
    # Assert
    for row in range(3):
        index = window.model.index(row)
        assert window.grid.visualRect(index).height() >= thumbnail_size
        assert index.data(Qt.ItemDataRole.DisplayRole) is None
        assert index.data(Qt.ItemDataRole.AccessibleTextRole).endswith(".png")

    # Arrange
    picture = window.grid.viewport().grab()
    rendered = picture.toImage()

    # Act
    scale = picture.devicePixelRatio()

    # Assert
    for row in range(3):
        rectangle = window.grid.visualRect(window.model.index(row))
        center_x = rectangle.center().x()
        colors = [
            rendered.pixelColor(int(center_x * scale), int(y * scale))
            for y in range(rectangle.top(), rectangle.bottom() + 1)
        ]
        # The blue stripe is at the image's bottom: a red-only sliver cannot pass.
        assert any(
            color.blue() > 180 and color.red() < 80 and color.green() < 100 for color in colors
        )

    # Act / Assert
    resized = 96 if thumbnail_size == 256 else 256
    window.grid.resize_thumbnails(resized)
    qtbot.waitUntil(
        lambda: all(
            window.grid.visualRect(window.model.index(row)).height() >= resized for row in range(3)
        )
    )
    # Act
    window.grid.setFixedWidth(resized + 44)
    qtbot.waitUntil(
        lambda: (
            window.grid.visualRect(window.model.index(1)).top()
            > window.grid.visualRect(window.model.index(0)).top()
        )
    )

    # Assert
    first = window.grid.visualRect(window.model.index(0))
    second = window.grid.visualRect(window.model.index(1))
    assert resized <= second.top() - first.top() <= resized + 8

    # Cleanup
    qtbot.waitUntil(lambda: not window.people_view.jobs and not window.search_view.jobs)
    window.close()
