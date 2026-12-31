"""Exercise local video import and document browsing with generated media."""

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QApplication, QPushButton
from pytestqt.qtbot import QtBot
from test_core import dataset

from focal.core.scanner import scan
from focal.core.search import SearchFilters
from focal.core.thumbnails import load_thumbnail
from focal.database.store import Store
from focal.services.tags import TagService
from focal.ui.main_window import MainWindow


def test_video_import_viewer_and_thumbnail_recovery(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=48000:cl=stereo",
            "-t",
            "3",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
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
    total_for_ai, ai_candidates = store.photos_for_ai()
    stills = list(ai_candidates)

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
    play_icon = player.play_button.icon().pixmap(18, 18).toImage()
    audio_icon = player.mute.icon().pixmap(18, 18).toImage()
    visible_buttons = [
        button for button in viewer.toolbar_bar.findChildren(QPushButton) if button.isVisible()
    ]

    # Assert
    assert [button.accessibleName() for button in visible_buttons] == [
        "Back",
        "Previous",
        "Next",
        "Full screen",
        "Add favorite",
    ]
    assert all(
        not button.text() and button.toolTip() and not button.icon().isNull()
        for button in [*visible_buttons, player.play_button, player.mute]
    )
    assert player.play_button.accessibleName() == "Play"
    assert player.mute.accessibleName() == "Mute"

    # Act
    player.play_button.click()
    qtbot.waitUntil(lambda: player.player.position() > 0)

    # Assert
    assert not thumbnail.isNull()
    assert player.player.isPlaying()
    assert player.play_button.accessibleName() == "Pause"
    assert player.play_button.icon().pixmap(18, 18).toImage() != play_icon
    assert viewer.total == 1
    assert viewer.current is not None and viewer.current.id == video.id

    # Act
    player.play_button.click()
    player.seek.setValue(1500)
    qtbot.waitUntil(lambda: player.player.position() == 1500)
    player.mute.click()
    viewer.fullscreen_button.click()

    # Assert
    assert not player.player.isPlaying()
    assert player.play_button.accessibleName() == "Play"
    assert player.play_button.icon().pixmap(18, 18).toImage() == play_icon
    assert player.audio.isMuted() and player.mute.accessibleName() == "Unmute"
    assert player.mute.icon().pixmap(18, 18).toImage() != audio_icon
    assert window.isFullScreen()
    assert not viewer.fullscreen_button.text()
    assert viewer.fullscreen_button.accessibleName() == "Exit full screen"

    # Act
    viewer.back_button.click()

    # Assert
    assert not player.source.isOpen()
    assert not player.player.isPlaying()
    assert clip.read_bytes() == original
    assert not window.isFullScreen()

    # Act
    window.show_photo(0, {"ranked_ids": (video.id, stills[0].id)})
    mixed_viewer = window.viewer
    assert mixed_viewer is not None
    qtbot.waitUntil(lambda: mixed_viewer.video is not None)
    mixed_viewer.navigate(1)
    qtbot.waitUntil(lambda: mixed_viewer.current is not None and not mixed_viewer.current.is_video)

    # Assert
    assert mixed_viewer.back_button.text() == "Back"
    assert mixed_viewer.fullscreen_button.text() == "Full screen"
    assert all(button.isVisible() and button.text() for button in mixed_viewer.image_buttons)

    # Arrange
    model = tmp_path / "test-model.bin"
    model.write_bytes(b"injected model")
    settings = QSettings(str(tmp_path / "transcript.ini"), QSettings.Format.IniFormat)
    settings.setValue("whisper_model", str(model))

    whisper = tmp_path / "whisper-cli"
    whisper.write_text(
        f"#!{sys.executable}\n"
        "import json, sys, wave\n"
        "from pathlib import Path\n"
        "args = sys.argv\n"
        "assert Path(args[args.index('-m') + 1]).read_bytes() == b'injected model'\n"
        "with wave.open(args[args.index('-f') + 1], 'rb') as audio:\n"
        "    assert (audio.getnchannels(), audio.getframerate()) == (1, 16000)\n"
        "output = Path(args[args.index('-of') + 1] + '.json')\n"
        "output.write_text(json.dumps({'transcription': [\n"
        "    {'offsets': {'from': 0, 'to': 1100}, 'text': 'A short opening'},\n"
        "    {'offsets': {'from': 1500, 'to': 2300}, 'text': 'First words'},\n"
        "]}))\n"
    )
    whisper.chmod(0o700)
    monkeypatch.setenv("PATH", os.pathsep.join((str(tmp_path), os.environ.get("PATH", ""))))

    # Act
    window.return_to_gallery()
    window.open_transcripts(video.id)
    transcript = window.transcript_dialog
    assert transcript is not None
    transcript.settings = settings
    transcript.transcribe_button.click()
    qtbot.waitUntil(lambda: transcript.results.count() == 2 and not transcript.jobs)
    transcript.copy_button.click()
    qtbot.waitUntil(lambda: not transcript.jobs)
    clipboard = QApplication.clipboard().text()
    transcript.reject()
    window.search_transcripts_button.click()
    search = window.transcript_dialog
    assert search is not None
    search.search_field.setText("first WORDS")
    search.search()
    qtbot.waitUntil(lambda: search.results.count() == 1 and not search.jobs)

    # Assert
    assert clipboard == "00:00:00  A short opening\n00:00:01  First words"
    assert search.detail.toPlainText() == "First words"

    # Act
    search.play_button.click()
    result_viewer = window.viewer
    assert result_viewer is not None
    qtbot.waitUntil(lambda: result_viewer.video is not None)
    result_player = result_viewer.video
    assert result_player is not None
    qtbot.waitUntil(lambda: result_player.player.position() == 1500)

    # Assert
    assert result_viewer.current is not None and result_viewer.current.id == video.id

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
