"""Verify photo grid layout behavior with synthetic local fixtures."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from pytestqt.qtbot import QtBot

from focal.core.scanner import scan
from focal.database.store import Store
from focal.ui.main_window import MainWindow


@pytest.mark.parametrize("thumbnail_size", [80, 160, 256])
def test_startup_thumbnails_show_complete_images(
    qtbot: QtBot, tmp_path: Path, thumbnail_size: int
) -> None:
    """Async thumbnail arrival must not leave Qt's uniform item height at text-only size."""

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
    # All image orientations must have space for the full icon and its caption.
    # Assert
    for row in range(3):
        rectangle = window.grid.visualRect(window.model.index(row))
        assert rectangle.height() >= thumbnail_size + window.grid.fontMetrics().height()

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
            window.grid.visualRect(window.model.index(row)).height()
            >= resized + window.grid.fontMetrics().height()
            for row in range(3)
        )
    )
    qtbot.waitUntil(lambda: not window.people_view.jobs and not window.search_view.jobs)
    window.close()
