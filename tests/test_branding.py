"""Verify pidx branding preserves existing libraries, cache ownership, and user preferences."""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QLabel
from pytestqt.qtbot import QtBot
from test_core import dataset

from focal import __version__
from focal.core.desktop import APP_ID, desktop_entry
from focal.core.paths import xdg_path
from focal.core.scanner import scan
from focal.core.search import SearchFilters
from focal.core.settings import AppConfig
from focal.core.thumbnails import CACHE_MARKER
from focal.database.store import Store
from focal.services.library import LibraryService
from focal.services.tags import TagService
from focal.ui import main_window


def test_pidx_reopens_legacy_catalog_cache_and_preferences(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify the name change retains existing photo IDs, organization, cache, and preferences."""
    # Arrange
    data_home, cache_home = tmp_path / "data", tmp_path / "cache"
    monkeypatch.setenv("XDG_DATA_HOME", str(data_home))
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_home))
    legacy = data_home / "focal"
    legacy.mkdir(parents=True)
    cache = cache_home / "focal/thumbnails"
    photos = tmp_path / "photos"
    dataset(photos, 1)
    original = (photos / "image-0.jpg").read_bytes()
    previous = Store(legacy / "library.sqlite")
    scan(previous, photos, cache, threading.Event())
    photo_id = previous.page()[0].id
    library = LibraryService(previous)
    library.favorite([photo_id])
    library.rating([photo_id], 4)
    TagService(previous).add(photo_id, "Keep")
    previous.engine.dispose()
    preferences = QSettings(str(tmp_path / "legacy-preferences.ini"), QSettings.Format.IniFormat)
    preferences.setValue("theme", "Dark")
    preferences.setValue("thumbnail_size", 208)
    settings_keys: list[tuple[str, str]] = []

    def existing_settings(organization: str, application: str) -> QSettings:
        """Expose the seeded preferences and record the namespace requested by the renamed UI."""
        settings_keys.append((organization, application))
        return preferences

    monkeypatch.setattr(main_window, "QSettings", existing_settings)

    # Act
    directory = xdg_path("XDG_DATA_HOME", ".local/share")
    reopened = Store(directory / "library.sqlite")
    window = main_window.MainWindow(reopened, cache, AppConfig(monitoring=False))
    qtbot.addWidget(window)
    window.show()
    qtbot.waitUntil(lambda: not window.busy() and window.model.total == 1)

    # Assert
    assert directory == legacy
    assert not (data_home / "pidx").exists()
    assert reopened.page(favorites=True)[0].id == photo_id
    assert reopened.count(filters=SearchFilters(tags=("Keep",), minimum_rating=4)) == 1
    assert (cache / CACHE_MARKER).read_text() == "Focal thumbnail cache v1\n"
    assert settings_keys == [("focal", "focal")]
    assert preferences.value("theme") == "Dark"
    assert window.grid.iconSize().width() == 208
    assert window.windowTitle().startswith("pidx ·")
    assert any(label.text() == "pidx" for label in window.findChildren(QLabel))
    assert (photos / "image-0.jpg").read_bytes() == original

    # Cleanup
    window.close()
    qtbot.waitUntil(lambda: not window.isVisible())
    reopened.engine.dispose()


def test_desktop_entry_uses_img_identity() -> None:
    """Verify desktop menus and taskbar grouping use the new display name and icon."""
    # Arrange
    command = ["/opt/pidx/bin/pidx"]

    # Act
    entry = desktop_entry(command)

    # Assert
    assert APP_ID == "io.github.pidx.img"
    assert "\nName=pidx\n" in entry
    assert "\nIcon=pidx\n" in entry
    assert "\nStartupWMClass=pidx\n" in entry


@pytest.mark.parametrize("command", ["pidx", "focal"])
def test_primary_and_legacy_commands_report_pidx(command: str) -> None:
    """Verify both installed entry points launch the renamed application."""
    # Arrange
    executable = Path(sys.executable).parent / command

    # Act
    result = subprocess.run(
        [str(executable), "--version"], capture_output=True, text=True, timeout=15
    )

    # Assert
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"pidx {__version__}"
