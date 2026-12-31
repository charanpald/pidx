"""Play a local video with inline transport controls."""

from pathlib import Path

from PySide6.QtCore import QEvent, QFile, QIODevice, QSignalBlocker, Qt, QTimer, QUrl
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget

from focal.ui.icons import ui_icon


class VideoPlayer(QWidget):
    """Own one read-only local video source and its playback controls."""

    def __init__(self, parent: QWidget) -> None:
        """Connect the Qt backend to play, pause, and seeking controls."""
        super().__init__(parent)
        self.source = QFile(self)
        self.player = QMediaPlayer(self)
        self.pending_seek_ms: int | None = None
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.output = QVideoWidget(self)
        self.player.setVideoOutput(self.output)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.output, 1)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        self.play_button = QPushButton(self)
        self.play_button.setMinimumSize(34, 32)
        self.play_button.clicked.connect(self.toggle_playback)
        controls.addWidget(self.play_button)
        self.seek = QSlider(Qt.Orientation.Horizontal, self)
        self.seek.setAccessibleName("Video position")
        self.seek.setRange(0, 0)
        self.seek.setEnabled(False)
        self.seek.setTracking(False)
        self.seek.valueChanged.connect(self.player.setPosition)
        controls.addWidget(self.seek, 1)
        self.mute = QPushButton(self)
        self.mute.setMinimumSize(34, 32)
        self.mute.setCheckable(True)
        self.mute.toggled.connect(self.audio.setMuted)
        controls.addWidget(self.mute)
        self.status = QLabel(self)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.status.hide()
        layout.addWidget(self.status)
        self.player.playbackStateChanged.connect(self.update_playback_state)
        self.audio.mutedChanged.connect(self.update_audio_state)
        self.player.positionChanged.connect(self.update_position)
        self.player.durationChanged.connect(self.update_duration)
        self.player.seekableChanged.connect(self.seek.setEnabled)
        self.player.mediaStatusChanged.connect(self.queue_pending_seek)
        self.player.errorOccurred.connect(self.show_error)
        self.update_playback_state(self.player.playbackState())
        self.update_audio_state(self.audio.isMuted())

    def changeEvent(self, event: QEvent) -> None:
        """Redraw transport icons when the active palette changes."""
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange:
            self.update_playback_state(self.player.playbackState())
            self.update_audio_state(self.audio.isMuted())

    def open_video(self, path: Path, start_ms: int | None = None) -> None:
        """Attach the local original for playback when the user presses Play."""
        self.clear()
        self.source.setFileName(str(path))
        if not self.source.open(QIODevice.OpenModeFlag.ReadOnly):
            self.show_error(QMediaPlayer.Error.ResourceError, self.source.errorString())
            return
        self.play_button.setEnabled(True)
        self.pending_seek_ms = start_ms
        self.player.setSourceDevice(self.source, QUrl.fromLocalFile(str(path)))

    def clear(self) -> None:
        """Stop playback and release the open file before leaving or changing videos."""
        self.pending_seek_ms = None
        self.player.stop()
        self.player.setSource(QUrl())
        self.source.close()
        self.play_button.setEnabled(False)
        self.status.hide()

    def seek_to(self, position_ms: int) -> None:
        """Seek to a transcript timestamp once the current media is ready."""
        self.pending_seek_ms = position_ms
        self.apply_pending_seek()

    def queue_pending_seek(self, status: QMediaPlayer.MediaStatus) -> None:
        """Wait until the backend finishes publishing its new media state."""
        if self.pending_seek_ms is not None and status == QMediaPlayer.MediaStatus.LoadedMedia:
            QTimer.singleShot(0, self.apply_pending_seek)

    def apply_pending_seek(self) -> None:
        """Apply a deferred seek as soon as the backend knows the seekable duration."""
        position_ms = self.pending_seek_ms
        if (
            position_ms is not None
            and self.player.isSeekable()
            and self.player.mediaStatus() != QMediaPlayer.MediaStatus.LoadingMedia
            and self.player.duration() > 0
        ):
            self.pending_seek_ms = None
            self.player.setPosition(min(position_ms, self.player.duration()))

    def toggle_playback(self) -> None:
        """Pause a playing clip or start a loaded clip."""
        if self.player.isPlaying():
            self.player.pause()
        else:
            self.player.play()

    def update_playback_state(self, state: QMediaPlayer.PlaybackState) -> None:
        """Show the action available for the current playback state."""
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        action = "Pause" if playing else "Play"
        self.play_button.setIcon(ui_icon("pause" if playing else "play", self.palette()))
        self.play_button.setAccessibleName(action)
        self.play_button.setToolTip(action)

    def update_audio_state(self, muted: bool) -> None:
        """Show whether sound is muted and label the action that reverses it."""
        action = "Unmute" if muted else "Mute"
        self.mute.setChecked(muted)
        self.mute.setIcon(ui_icon("muted" if muted else "speaker", self.palette()))
        self.mute.setAccessibleName(action)
        self.mute.setToolTip(action)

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
