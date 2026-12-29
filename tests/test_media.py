"""Exercise local video import and document browsing with generated media."""

import json
import shutil
import subprocess
import threading
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from pytestqt.qtbot import QtBot
from test_core import dataset

from focal.core.scanner import scan
from focal.core.search import SearchFilters
from focal.core.thumbnails import load_thumbnail
from focal.database.store import Store
from focal.services.tags import TagService
from focal.ui.main_window import MainWindow


def test_video_import_viewer_and_thumbnail_recovery(qtbot: QtBot, tmp_path: Path) -> None:
    """Catalog a generated clip, play it in the video gallery, and release it on Back."""
    # Arrange
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None or shutil.which("ffprobe") is None:
        pytest.skip("Local FFmpeg tools are required to generate and index a synthetic clip")
    root, cache = tmp_path / "library", tmp_path / "cache"
    dataset(root, count=1)
    clip = root / "test.MP4"
    subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=blue:s=96x64:r=15",
            "-t",
            "3",
            "-c:v",
            "mpeg4",
            str(clip),
        ],
        check=True,
        timeout=20,
    )
    original = clip.read_bytes()
    store = Store(tmp_path / "catalog")
    cancel = threading.Event()

    # Act
    first = scan(store, root, cache, cancel)
    second = scan(store, root, cache, cancel)
    videos = store.page(filters=SearchFilters(videos_only=True))
    total_for_ai, stills = store.photos_for_ai()

    # Assert
    assert first == (2, 0)
    assert second == (0, 0)
    assert total_for_ai == 1
    assert [photo.filename for photo in stills] == ["image-0.jpg"]
    assert len(videos) == 1
    video = videos[0]
    assert video.is_video and (video.width, video.height) == (96, 64)
    assert float(json.loads(video.metadata_json)["DurationSeconds"]) == pytest.approx(3)

    # Act
    Path(video.thumbnail).unlink()
    thumbnail = load_thumbnail(video)
    window = MainWindow(store, cache)
    qtbot.addWidget(window)
    window.show()
    window.sidebar.setCurrentItem(window.sidebar.findItems("Videos", Qt.MatchFlag.MatchExactly)[0])
    qtbot.waitUntil(lambda: window.model.rowCount() == 1)
    window.open_photo(window.model.index(0))
    viewer = window.viewer
    assert viewer is not None
    qtbot.waitUntil(lambda: viewer.video is not None)
    player = viewer.video
    assert player is not None
    qtbot.waitUntil(lambda: player.player.duration() > 0)
    player.play_button.click()
    qtbot.waitUntil(lambda: player.player.position() > 0)

    # Assert
    assert not thumbnail.isNull()
    assert player.player.isPlaying()
    assert viewer.total == 1
    assert viewer.current is not None and viewer.current.id == video.id

    # Act
    player.play_button.click()
    player.seek.setValue(1500)
    qtbot.waitUntil(lambda: player.player.position() == 1500)

    # Assert
    assert not player.player.isPlaying()

    # Act
    window.return_to_gallery()

    # Assert
    assert not player.source.isOpen()
    assert not player.player.isPlaying()
    assert clip.read_bytes() == original

    # Cleanup
    qtbot.waitUntil(lambda: not window.busy())
    window.close()


def test_documents_sidebar_and_manual_decisions(qtbot: QtBot, tmp_path: Path) -> None:
    """Use the document filter for gallery and viewer navigation without an AI model."""
    # Arrange
    root, cache = tmp_path / "library", tmp_path / "cache"
    dataset(root, count=2)
    store = Store(tmp_path / "catalog")
    scan(store, root, cache, threading.Event())
    document, snapshot = store.page()
    TagService(store).add(document.id, "Document")
    window = MainWindow(store, cache)
    qtbot.addWidget(window)
    window.show()

    # Act
    window.sidebar.setCurrentItem(
        window.sidebar.findItems("Documents", Qt.MatchFlag.MatchExactly)[0]
    )
    qtbot.waitUntil(lambda: window.model.rowCount() == 1)
    window.open_photo(window.model.index(0))
    viewer = window.viewer
    assert viewer is not None
    qtbot.waitUntil(lambda: viewer.current is not None)

    # Assert
    assert viewer.current is not None and viewer.current.id == document.id
    assert viewer.total == 1

    # Act
    window.return_to_gallery()
    TagService(store).set_manual_tag([document.id], "document", accepted=False, images_only=True)
    TagService(store).add(snapshot.id, "document")
    refreshed = store.page(filters=SearchFilters(documents_only=True))

    # Assert
    assert [photo.id for photo in refreshed] == [snapshot.id]

    # Cleanup
    qtbot.waitUntil(lambda: not window.busy())
    window.close()
