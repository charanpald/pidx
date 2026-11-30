"""Verify release behavior with synthetic local fixtures."""

from __future__ import annotations

import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtWidgets import QMessageBox
from pytestqt.qtbot import QtBot
from sqlalchemy import select
from test_core import dataset

from focal import __version__
from focal.core.desktop import APP_ID, desktop_entry, install_desktop
from focal.core.scanner import scan
from focal.core.settings import AppConfig
from focal.database.store import Photo, Store
from focal.main import restart_arguments, restart_command
from focal.ui.main_window import MainWindow
from focal.ui.places_view import PlacesView


def test_cli_version_and_isolated_startup_do_not_touch_user_storage(tmp_path: Path) -> None:
    """Verify cli version and isolated startup do not touch user storage."""

    # Arrange
    env = dict(
        os.environ,
        QT_QPA_PLATFORM="offscreen",
        XDG_DATA_HOME=str(tmp_path / "user-data"),
        XDG_CACHE_HOME=str(tmp_path / "user-cache"),
        XDG_CONFIG_HOME=str(tmp_path / "user-config"),
    )

    # Act
    result = subprocess.run(
        [sys.executable, "-m", "focal.main", "--version"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )

    # Assert
    assert result.returncode == 0 and result.stdout.strip() == f"pidx {__version__}"

    # Act
    result = subprocess.run(
        [sys.executable, "-m", "focal.main", "--smoke-test"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )

    # Assert
    assert result.returncode == 0, result.stderr
    assert "isolated startup OK" in result.stdout
    assert list(tmp_path.iterdir()) == []


def test_desktop_install_quotes_paths_and_bundles_icon(tmp_path: Path) -> None:
    """Verify desktop install quotes paths and bundles icon."""

    # Arrange
    executable = tmp_path / "Application with spaces" / "focal"
    executable.parent.mkdir()
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)

    # Act
    paths = install_desktop(tmp_path / "desktop", [str(executable)])
    desktop = next(path for path in paths if path.suffix == ".desktop")

    # Assert
    assert f'Exec="{executable}"' in desktop.read_text()
    assert desktop.name == f"{APP_ID}.desktop"
    assert next(path for path in paths if path.suffix == ".svg").read_bytes().startswith(b"<svg")
    assert "100%%" in desktop_entry(["/tmp/100%/focal"])

    # Act / Assert
    with pytest.raises(ValueError):
        desktop_entry(["/tmp/bad\ncommand"])

    # Act / Assert
    import shutil

    if shutil.which("desktop-file-validate"):
        subprocess.run(["desktop-file-validate", str(desktop)], check=True)


def test_frozen_restart_relaunches_binary_without_python_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify frozen restart relaunches binary without python flags."""

    # Arrange
    # Act
    observed_restart_arguments_1 = restart_arguments()

    # Assert
    assert observed_restart_arguments_1 == ["-m", "focal.main"]

    # Arrange
    monkeypatch.setattr(sys, "frozen", True, raising=False)

    # Act
    observed_restart_arguments_2 = restart_arguments()

    # Assert
    assert observed_restart_arguments_2 == []

    # Arrange
    monkeypatch.setenv("APPIMAGE", "/persistent/pidx.AppImage")

    # Act
    observed_restart_command_3 = restart_command()

    # Assert
    assert observed_restart_command_3 == ("/persistent/pidx.AppImage", [])


def test_keyboard_navigation_and_accessible_names(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify keyboard navigation and accessible names."""

    # Arrange
    # Act
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail(str(args[-1])))
    window = MainWindow(Store(tmp_path / "db"), tmp_path / "cache", AppConfig(monitoring=False))
    qtbot.addWidget(window)
    window.show()
    window.activateWindow()
    qtbot.waitUntil(lambda: not window.busy())

    # Assert
    assert window.sidebar.accessibleName() == "Library sections"
    assert window.grid.accessibleName() == "Photo library"

    # Act
    qtbot.keyClick(window, Qt.Key.Key_F, modifier=Qt.KeyboardModifier.ControlModifier)
    qtbot.waitUntil(window.search_view.query.hasFocus)

    # Assert
    assert window.showing_search

    # Arrange
    window.sidebar.setCurrentRow(0)

    # Act
    qtbot.keyClick(window, Qt.Key.Key_3, modifier=Qt.KeyboardModifier.AltModifier)

    # Assert
    assert window.showing_search

    # Act / Assert
    qtbot.keyClick(window, Qt.Key.Key_F, modifier=Qt.KeyboardModifier.ControlModifier)
    qtbot.waitUntil(window.search_view.query.hasFocus)
    window.close()
    qtbot.waitUntil(lambda: not window.isVisible())


def test_places_search_and_keyboard_navigation(qtbot: QtBot, tmp_path: Path) -> None:
    """Filter the city picker and browse its photos with the keyboard."""

    # Arrange
    root = tmp_path / "photos"
    dataset(root, 3)
    store = Store(tmp_path / "db")
    scan(store, root, tmp_path / "cache", __import__("threading").Event())
    with store.session.begin() as session:
        first, second, _ = session.scalars(select(Photo).order_by(Photo.id)).all()
        first.latitude, first.longitude = 51.50853, -0.12574
        second.latitude, second.longitude = -33.86785, 151.20732
        selected_photo_id = second.id
    pool = QThreadPool()
    view = PlacesView(store, pool, pool)
    qtbot.addWidget(view)
    view.show()

    # Act
    view.reload()
    qtbot.waitUntil(
        lambda: not view.jobs and view.locations.topLevelItemCount() == 3 and view.model.total == 2
    )
    australia, uk = view.locations.topLevelItem(1), view.locations.topLevelItem(2)

    # Assert
    assert view.locations.accessibleName() == "Photo places"
    assert australia is not None and australia.text(0) == "Australia (1)"
    assert uk is not None and uk.text(0) == "United Kingdom (1)"
    assert australia.childCount() == uk.childCount() == 1
    assert not australia.isExpanded()

    # Act
    qtbot.keyClicks(view.search, "Sydney")
    qtbot.keyClick(view.locations, Qt.Key.Key_Down)
    qtbot.keyClick(view.locations, Qt.Key.Key_Right)
    qtbot.waitUntil(lambda: view.model.total == 1)
    selected = view.model.photo_at(0)
    item = view.locations.currentItem()

    # Assert
    assert uk.isHidden()
    assert australia.isExpanded()
    assert item is not None and item.parent() == australia
    assert item.text(0) == "Sydney, New South Wales (1)"
    assert selected is not None and selected.id == selected_photo_id

    # Act
    qtbot.keyClick(view.locations, Qt.Key.Key_Home)
    qtbot.waitUntil(lambda: view.model.total == 2)

    # Assert
    assert view.title.text() == "All geotagged photos"

    # Cleanup
    view.shutdown()
    qtbot.waitUntil(lambda: not view.jobs)
    pool.waitForDone()


def test_rating_index_migration_preserves_catalog_and_avoids_sort(tmp_path: Path) -> None:
    """Verify rating index migration preserves catalog and avoids sort."""

    # Arrange
    store = Store(tmp_path / "db")
    with store.session.begin() as session:
        session.add(
            Photo(
                path="/original",
                folder="/",
                filename="original",
                size=1,
                mtime_ns=1,
                width=1,
                height=1,
                checksum="synthetic",
                thumbnail="/cache",
                favorite=True,
                rating=5,
            )
        )
    with store.engine.begin() as connection:
        connection.exec_driver_sql("DROP INDEX ix_photos_release_rating")
        connection.exec_driver_sql("UPDATE alembic_version SET version_num='0005_library'")
    store.engine.dispose()

    # Act
    store = Store(tmp_path / "db")

    # Assert
    assert store.page()[0].favorite and store.page()[0].rating == 5

    # Arrange
    with store.engine.connect() as connection:
        plan = list(
            connection.exec_driver_sql(
                "EXPLAIN QUERY PLAN SELECT id FROM photos WHERE trashed=0 AND missing=0 ORDER BY rating DESC,id LIMIT 200"
            )
        )

    # Act
    details = " ".join(str(row[-1]) for row in plan)

    # Assert
    assert "ix_photos_release_rating" in details and "TEMP B-TREE" not in details


def test_desktop_and_appstream_ids_match() -> None:
    """Verify desktop and appstream ids match."""

    # Arrange
    root = Path(__file__).resolve().parents[1]

    # Act
    component = ET.parse(root / "packaging" / f"{APP_ID}.metainfo.xml").getroot()

    # Assert
    assert component.findtext("id") == APP_ID
    assert component.findtext("launchable") == f"{APP_ID}.desktop"
    assert (root / "resources/icons/pidx.svg").read_bytes() == (
        root / "src/focal/resources/pidx.svg"
    ).read_bytes()
