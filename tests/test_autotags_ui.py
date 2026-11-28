"""Verify automatic tag grouping and scoped browsing with synthetic photos."""

import threading
from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot
from test_core import dataset

from focal.core.scanner import scan
from focal.database.store import Photo, Store
from focal.services.tags import TagService
from focal.ui.main_window import MainWindow
from focal.ui.photo_viewer import PhotoViewer


def test_autotags_groups_visible_ai_labels_and_browses_group(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Require six matches and keep counts, grid rows, and viewer navigation in agreement."""

    # Arrange
    root, cache = tmp_path / "photos", tmp_path / "cache"
    dataset(root, 10)
    store = Store(tmp_path / "catalog.sqlite")
    scan(store, root, cache, threading.Event())
    photos = store.page()
    Path(photos[7].path).unlink()
    service = TagService(store)
    with store.session.begin() as session:
        for row, photo in enumerate(photos):
            labels = [("Dog", 0.9)]
            if row != 5:
                labels.append(("Cat", 0.8))
            checksum = photo.checksum if row != 9 else "obsolete"
            service.suggest(session, photo.id, checksum, "synthetic", labels)
        missing = session.get_one(Photo, photos[7].id)
        missing.missing = True
        trashed = session.get_one(Photo, photos[6].id)
        trashed.trashed = True
    dog_id = next(tag.id for tag in service.tags(photos[0].id) if tag.name == "Dog")
    rejected_photo = photos[8]
    for tag in service.tags(rejected_photo.id):
        service.review(rejected_photo.id, tag.id, accepted=False)
    service.review(photos[0].id, dog_id, accepted=True)
    for photo in photos[:6]:
        service.add(photo.id, "Manual")
    window = MainWindow(store, cache)
    qtbot.addWidget(window)
    view = window.autotags_view
    names = [window.sidebar.item(i).text() for i in range(window.sidebar.count())]
    opened: list[tuple[int, int]] = []

    def inspect_viewer(viewer: PhotoViewer) -> int:
        """Capture the decoded photo and count for the viewer's selected filter."""
        qtbot.waitUntil(lambda: not viewer.jobs)
        if viewer.current is not None:
            opened.append((viewer.current.id, viewer.total))
        return 0

    monkeypatch.setattr(PhotoViewer, "exec", inspect_viewer)

    # Act
    window.show()
    window.sidebar.setCurrentRow(names.index("Autotags"))
    qtbot.waitUntil(lambda: view.model.total == 6)
    view.grid.activated.emit(view.model.index(0, 0))
    qtbot.waitUntil(lambda: view.model.total == 6)

    # Assert
    assert view.isVisible()
    assert view.groups.count() == 1
    assert view.groups.item(0).text() == "Dog · 6"
    assert {photo.id for photo in view.model.photos} == {photo.id for photo in photos[:6]}
    assert opened == [(photos[0].id, 6)]

    # Act
    photo = photos[5]
    with store.session.begin() as session:
        service.suggest(
            session, photo.id, photo.checksum, "synthetic", [("Dog", 0.9), ("Cat", 0.8)]
        )
    window.search_view.tagsChanged.emit()
    qtbot.waitUntil(lambda: view.groups.count() == 2)
    selected_group = view.groups.currentItem().text()
    view.groups.setCurrentRow(0)
    qtbot.waitUntil(lambda: view.model.total == 6)

    # Assert
    assert selected_group == "Dog · 6"
    assert view.groups.currentItem().text() == "Cat · 6"
    assert view.model.filters is not None and view.model.filters.autotag_id != dog_id

    # Cleanup
    window.close()
    qtbot.waitUntil(lambda: not window.isVisible())
