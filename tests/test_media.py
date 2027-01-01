"""Exercise local video import and document browsing with generated media."""

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtMultimedia import QAudioBuffer, QAudioBufferOutput, QAudioDevice
from PySide6.QtWidgets import QApplication, QPushButton, QWidget
from pytestqt.qtbot import QtBot
from test_core import dataset

from focal.core.media_tools import WHISPER_LARGE_MODEL, whisper_setup_root
from focal.core.scanner import scan
from focal.core.search import SearchFilters
from focal.core.thumbnails import load_thumbnail
from focal.database.store import Store
from focal.services.tags import TagService
from focal.ui.main_window import MainWindow
from focal.ui.video_player import VideoPlayer


def test_video_audio_rebinds_when_the_system_changes_output(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Route video audio to the new default without losing the user's mute choice."""
    # Arrange
    parent = QWidget()
    qtbot.addWidget(parent)
    view = VideoPlayer(parent)
    view.audio.setMuted(True)
    new_device = Mock(spec=QAudioDevice)
    new_device.isNull.return_value = False
    set_device = Mock()
    monkeypatch.setattr(view.audio_devices, "defaultAudioOutput", Mock(return_value=new_device))
    monkeypatch.setattr(view.audio, "setDevice", set_device)

    # Act
    view.audio_devices.audioOutputsChanged.emit()

    # Assert
    set_device.assert_called_once_with(new_device)
    assert view.audio.isMuted()
    assert view.mute.accessibleName() == "Unmute"


def test_video_import_viewer_and_thumbnail_recovery(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catalog a generated clip, play it in the video gallery, and release it on Back."""
    # Arrange
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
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
            "sine=frequency=440:sample_rate=48000",
            "-af",
            "volume=0.1",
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
    window.settings = QSettings(str(tmp_path / "video-settings.ini"), QSettings.Format.IniFormat)
    qtbot.addWidget(window)
    window.show()
    window.sidebar.setCurrentItem(window.sidebar.findItems("Videos", Qt.MatchFlag.MatchExactly)[0])
    qtbot.waitUntil(lambda: window.model.rowCount() == 1)
    index = window.model.index(0)
    qtbot.waitUntil(
        lambda: window.model.photo_at(0) is not None and window.grid.visualRect(index).isValid()
    )
    point = window.grid.visualRect(index).center()
    qtbot.mouseClick(
        window.grid.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.ControlModifier,
        pos=point,
    )

    # Assert
    assert window.viewer is None and window.grid.selectionModel().isSelected(index)

    # Act
    qtbot.mouseClick(window.grid.viewport(), Qt.MouseButton.LeftButton, pos=point)
    viewer = window.viewer
    assert viewer is not None
    qtbot.waitUntil(lambda: viewer.video is not None)
    player = viewer.video
    assert player is not None
    audio_buffers = QAudioBufferOutput(player)
    decoded_frames: list[int] = []

    def receive_audio(buffer: QAudioBuffer) -> None:
        """Count frames of decoded audio independently of the host sound server."""
        decoded_frames.append(buffer.frameCount())

    audio_buffers.audioBufferReceived.connect(receive_audio)
    player.player.setAudioBufferOutput(audio_buffers)
    qtbot.waitUntil(lambda: player.player.isPlaying() and sum(decoded_frames) > 0)
    pause_icon = player.play_button.icon().pixmap(18, 18).toImage()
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
    assert not thumbnail.isNull()
    assert player.player.isPlaying()
    assert player.player.hasAudio() and player.player.audioOutput() is player.audio
    assert not player.audio.isMuted() and player.audio.volume() > 0
    assert player.play_button.accessibleName() == "Pause"
    assert player.mute.accessibleName() == "Mute"
    assert viewer.total == 1
    assert viewer.current is not None and viewer.current.id == video.id

    # Act
    player.play_button.click()
    player.seek.setValue(1500)
    qtbot.waitUntil(lambda: player.player.position() == 1500)
    player.mute.click()
    player.volume.setValue(40)
    player.volume.setFocus()
    qtbot.keyClick(player.volume, Qt.Key.Key_Left)
    viewer.fullscreen_button.click()

    # Assert
    assert not player.player.isPlaying()
    assert player.play_button.accessibleName() == "Play"
    assert player.play_button.icon().pixmap(18, 18).toImage() != pause_icon
    assert player.audio.isMuted() and player.mute.accessibleName() == "Unmute"
    assert player.mute.icon().pixmap(18, 18).toImage() != audio_icon
    assert player.volume.value() == 35 and player.volume.accessibleName() == "Video volume"
    assert player.audio.volume() == pytest.approx(0.35)
    assert player.volume.toolTip() == "Volume 35%"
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
    current = whisper_setup_root() / "current"
    current.mkdir(parents=True)
    model = current / WHISPER_LARGE_MODEL
    model.write_bytes(b"injected model")
    (current / "active-model").symlink_to(model.name)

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
    positions = [result_player.player.position()]
    result_player.player.positionChanged.connect(positions.append)
    qtbot.waitUntil(
        lambda: result_player.player.isPlaying() and result_player.player.position() >= 1500
    )

    # Assert
    assert result_viewer.current is not None and result_viewer.current.id == video.id
    assert next(position for position in positions if position > 0) >= 1500
    assert result_player.volume.value() == 35 and result_player.audio.volume() == pytest.approx(
        0.35
    )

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
