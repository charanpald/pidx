"""Play a local video with inline transport controls."""

from pathlib import Path

from PySide6.QtCore import QFile, QIODevice, QSignalBlocker, Qt, QUrl
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget


class VideoPlayer(QWidget):
    """Own one read-only local video source and its playback controls."""

    def __init__(self, parent: QWidget) -> None:
        """Connect the Qt backend to play, pause, and seeking controls."""
        super().__init__(parent)
        self.source = QFile(self)
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.output = QVideoWidget(self)
        self.player.setVideoOutput(self.output)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.output, 1)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        self.play_button = QPushButton("Play", self)
        self.play_button.clicked.connect(self.toggle_playback)
        controls.addWidget(self.play_button)
        self.seek = QSlider(Qt.Orientation.Horizontal, self)
        self.seek.setAccessibleName("Video position")
        self.seek.setRange(0, 0)
        self.seek.setEnabled(False)
        self.seek.setTracking(False)
        self.seek.valueChanged.connect(self.player.setPosition)
        controls.addWidget(self.seek, 1)
        self.mute = QPushButton("Mute", self)
        self.mute.setCheckable(True)
        self.mute.toggled.connect(self.audio.setMuted)
        controls.addWidget(self.mute)
        self.status = QLabel(self)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.status.hide()
        layout.addWidget(self.status)
        self.player.playbackStateChanged.connect(self.update_playback_state)
        self.player.positionChanged.connect(self.update_position)
        self.player.durationChanged.connect(self.update_duration)
        self.player.seekableChanged.connect(self.seek.setEnabled)
        self.player.errorOccurred.connect(self.show_error)

    def open_video(self, path: Path) -> None:
        """Attach the local original for playback when the user presses Play."""
        self.clear()
        self.source.setFileName(str(path))
        if not self.source.open(QIODevice.OpenModeFlag.ReadOnly):
            self.show_error(QMediaPlayer.Error.ResourceError, self.source.errorString())
            return
        self.play_button.setEnabled(True)
        self.player.setSourceDevice(self.source, QUrl.fromLocalFile(str(path)))

    def clear(self) -> None:
        """Stop playback and release the open file before leaving or changing videos."""
        self.player.stop()
        self.player.setSource(QUrl())
        self.source.close()
        self.play_button.setEnabled(False)
        self.status.hide()

    def toggle_playback(self) -> None:
        """Pause a playing clip or start a loaded clip."""
        if self.player.isPlaying():
            self.player.pause()
        else:
            self.player.play()

    def update_playback_state(self, state: QMediaPlayer.PlaybackState) -> None:
        """Keep the transport button's label in sync with the backend."""
        self.play_button.setText(
            "Pause" if state == QMediaPlayer.PlaybackState.PlayingState else "Play"
        )

    def update_position(self, position_ms: int) -> None:
        """Reflect playback progress without requesting a new seek."""
        if not self.seek.isSliderDown():
            with QSignalBlocker(self.seek):
                self.seek.setValue(min(position_ms, self.seek.maximum()))

    def update_duration(self, duration_ms: int) -> None:
        """Update the seek control's millisecond range for the loaded video."""
        with QSignalBlocker(self.seek):
            self.seek.setMaximum(min(duration_ms, 2**31 - 1))

    def show_error(self, error: QMediaPlayer.Error, message: str) -> None:
        """Report unavailable playback without blocking navigation to another item."""
        self.play_button.setEnabled(False)
        self.status.setText(f"Unable to play video. {message}")
        self.status.show()
