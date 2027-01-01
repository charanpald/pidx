"""Find spoken text, read local transcripts, and open timestamped video matches."""

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from focal.ai.whisper_setup import WhisperSetup, setup_download_size
from focal.core.jobs import CancellationToken, Job
from focal.core.media_tools import installed_whisper_model
from focal.services.transcripts import TranscriptLine, TranscriptService, transcript_time

PAGE_SIZE = 100


def choose_whisper_model(parent: QWidget, settings: QSettings) -> str:
    """Remember an explicitly selected local whisper.cpp model for all video tools."""
    filename, _ = QFileDialog.getOpenFileName(
        parent,
        "Select local Whisper model",
        str(settings.value("whisper_model", "", type=str) or ""),
        "Whisper models (*.bin);;All files (*)",
    )
    if filename:
        settings.setValue("whisper_model", filename)
    return filename


class TranscriptDialog(QDialog):
    """Display one video's transcript or search all saved video transcripts."""

    playRequested = Signal(int, object)

    def __init__(
        self,
        service: TranscriptService,
        settings: QSettings,
        submit: Callable[[Job, Callable[[str], None]], None],
        parent: QWidget,
        photo_id: int | None = None,
    ) -> None:
        """Bind worker-backed transcript actions to a scoped, cancellable dialog."""
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(
            "Video transcript" if photo_id is not None else "Search video transcripts"
        )
        self.resize(740, 560)
        self.service, self.settings, self.submit = service, settings, submit
        self.photo_id = photo_id
        self.jobs: set[Job] = set()
        self.setup = WhisperSetup()
        self.setup_job: Job | None = None
        self.transcription: Job | None = None
        self.search_job: Job | None = None
        self.closed = False
        self.offset = 0
        self.query = ""
        self.lines: list[TranscriptLine] = []

        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        self.search_field = QLineEdit()
        self.search_field.setAccessibleName("Words in transcript")
        self.search_field.setPlaceholderText("Find spoken words")
        self.search_field.returnPressed.connect(self.search)
        search_button = QPushButton("Search")
        search_button.clicked.connect(self.search)
        header.addWidget(self.search_field, 1)
        header.addWidget(search_button)
        self.setup_button = QPushButton("Download Whisper setup")
        self.setup_button.clicked.connect(self.download_setup)
        download_size = setup_download_size()
        self.setup_button.setEnabled(download_size is not None)
        self.setup_button.setToolTip(
            f"Download Whisper Base, whisper-cli, FFmpeg, and ffprobe ({download_size / 1024**2:.0f} MiB)."
            if download_size is not None
            else "Automatic setup requires desktop Linux x86-64 or ARM64. Local tools and model files can be used manually."
        )
        header.addWidget(self.setup_button)
        layout.addLayout(header)

        self.results = QListWidget()
        self.results.setAccessibleName("Timestamped transcript lines")
        self.results.currentRowChanged.connect(self.select_line)
        self.results.itemActivated.connect(self.open_line)
        layout.addWidget(self.results, 1)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setAccessibleName("Selected transcript line")
        self.detail.setMaximumHeight(90)
        layout.addWidget(self.detail)

        paging = QHBoxLayout()
        self.previous = QPushButton("Previous page")
        self.previous.clicked.connect(lambda: self.page(-PAGE_SIZE))
        self.next = QPushButton("Next page")
        self.next.clicked.connect(lambda: self.page(PAGE_SIZE))
        self.play_button = QPushButton("Open at timestamp")
        self.play_button.clicked.connect(self.open_line)
        self.play_button.setEnabled(False)
        paging.addWidget(self.previous)
        paging.addWidget(self.next)
        paging.addStretch(1)
        paging.addWidget(self.play_button)
        layout.addLayout(paging)

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        self.transcribe_button = QPushButton("Transcribe with Whisper")
        self.transcribe_button.clicked.connect(self.transcribe)
        self.model_button = QPushButton("Whisper model…")
        self.model_button.clicked.connect(self.choose_model)
        self.copy_button = QPushButton("Copy transcript")
        self.copy_button.clicked.connect(self.copy_transcript)
        for button in (self.transcribe_button, self.model_button, self.copy_button):
            button.setVisible(photo_id is not None)
            actions.addWidget(button)
        self.cancel_transcription = QPushButton("Cancel transcription")
        self.cancel_transcription.clicked.connect(self.cancel_job)
        self.cancel_transcription.hide()
        actions.addWidget(self.cancel_transcription)
        actions.addStretch(1)
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.reject)
        actions.addWidget(close_button)
        layout.addLayout(actions)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self.finished.connect(self.cancel_jobs)
        self.load_page()

    def run(self, job: Job, failed: Callable[[str], None]) -> None:
        """Track a worker so closing the dialog can discard obsolete results."""
        self.jobs.add(job)
        job.signals.finished.connect(lambda: self.jobs.discard(job))
        self.submit(job, failed)

    def search(self) -> None:
        """Start a new literal phrase search at the first results page."""
        self.query = self.search_field.text().strip()
        self.offset = 0
        self.load_page()

    def page(self, step: int) -> None:
        """Move to the previous or next page of timestamped lines."""
        self.offset = max(0, self.offset + step)
        self.load_page()

    def load_page(self) -> None:
        """Read one page off the GUI thread and show it only if still current."""
        if self.search_job is not None:
            self.search_job.cancel.set()
        self.previous.setEnabled(False)
        self.next.setEnabled(False)
        self.lines = []
        self.results.clear()
        self.select_line(-1)
        query, offset = self.query, self.offset
        job = Job(
            lambda cancel, progress: self.service.lines(query, self.photo_id, offset, PAGE_SIZE + 1)
        )
        self.search_job = job

        def ready(lines: list[TranscriptLine]) -> None:
            """Populate results and enable paging for this search generation."""
            if self.closed or self.search_job is not job:
                return
            self.lines = lines[:PAGE_SIZE]
            self.results.clear()
            for line in self.lines:
                prefix = f"{line.filename} · " if self.photo_id is None else ""
                self.results.addItem(f"{prefix}{transcript_time(line.start_ms)}  {line.text}")
            self.results.setCurrentRow(0 if self.lines else -1)
            self.select_line(self.results.currentRow())
            self.previous.setEnabled(offset > 0)
            self.next.setEnabled(len(lines) > PAGE_SIZE)
            if self.transcription is None and self.setup_job is None:
                self.status.setText(
                    ""
                    if lines
                    else (
                        "No matching transcript lines."
                        if query
                        else (
                            "No transcript lines yet. Open a video and transcribe it with Whisper."
                            if self.photo_id is None
                            else "No transcript lines for this video."
                        )
                    )
                )

        def failed(_: str) -> None:
            """Report a failed query only when its results are still relevant."""
            if not self.closed and self.search_job is job:
                self.status.setText("Could not load transcript lines.")

        job.signals.result.connect(ready)
        self.run(job, failed)

    def select_line(self, row: int) -> None:
        """Expose the selected line's full plain text and enable its playback action."""
        selected = 0 <= row < len(self.lines)
        self.detail.setPlainText(self.lines[row].text if selected else "")
        self.play_button.setEnabled(selected)

    def open_line(self, _item: QListWidgetItem | bool = False) -> None:
        """Close the dialog and request the selected video's exact segment start."""
        row = self.results.currentRow()
        if 0 <= row < len(self.lines):
            line = self.lines[row]
            self.accept()
            self.playRequested.emit(line.photo_id, line.start_ms)

    def choose_model(self) -> str:
        """Remember an explicitly selected local whisper.cpp model file."""
        filename = choose_whisper_model(self, self.settings)
        if filename:
            self.status.setText(f"Whisper model selected: {Path(filename).name}")
        return filename

    def download_setup(self) -> None:
        """Install the complete local Whisper setup only from the explicit button."""
        if (
            self.transcription is not None
            or self.setup_job is not None
            or setup_download_size() is None
        ):
            return
        job = Job(self.setup.install)
        self.setup_job = job
        self.setup_button.setEnabled(False)
        self.transcribe_button.setEnabled(False)
        self.model_button.setEnabled(False)
        self.cancel_transcription.setText("Cancel download")
        self.cancel_transcription.setEnabled(True)
        self.cancel_transcription.show()
        self.status.setText("Preparing Whisper setup…")

        def ready(model: Path | None) -> None:
            """Report readiness while letting the user choose when to transcribe."""
            if not self.closed and model is not None:
                self.status.setText(
                    "Whisper setup is ready. Open a video and choose Transcribe with Whisper."
                )

        def failed(traceback: str) -> None:
            """Report a failed setup without replacing a user's existing tools."""
            if not self.closed:
                self.status.setText(traceback.strip().splitlines()[-1])

        def finished() -> None:
            """Restore manual and automatic choices when installation is finished."""
            self.setup_job = None
            if not self.closed:
                if job.cancel.is_set():
                    self.status.setText("Whisper setup cancelled.")
                self.setup_button.setEnabled(True)
                self.transcribe_button.setEnabled(True)
                self.model_button.setEnabled(True)
                self.cancel_transcription.hide()

        job.signals.progress.connect(self.status.setText)
        job.signals.result.connect(ready)
        job.signals.finished.connect(finished)
        self.run(job, failed)

    def transcribe(self) -> None:
        """Explicitly start local transcription for the selected video."""
        photo_id = self.photo_id
        if photo_id is None or self.transcription is not None or self.setup_job is not None:
            return
        manual = str(self.settings.value("whisper_model", "", type=str) or "")
        model = Path(manual) if manual and Path(manual).is_file() else installed_whisper_model()
        if model is None:
            selected = self.choose_model()
            model = Path(selected) if selected else None
        if not model:
            return
        job = Job(
            lambda cancel, progress: self.service.transcribe(
                photo_id, Path(model), cancel, progress
            )
        )
        self.transcription = job
        self.setup_button.setEnabled(False)
        self.transcribe_button.setEnabled(False)
        self.model_button.setEnabled(False)
        self.cancel_transcription.setText("Cancel transcription")
        self.cancel_transcription.setEnabled(True)
        self.cancel_transcription.show()
        self.status.setText("Preparing transcription…")

        def ready(count: int | None) -> None:
            """Refresh completed transcript lines or explain a cancelled operation."""
            if self.closed:
                return
            if count is None:
                self.status.setText("Transcription cancelled.")
            else:
                self.search_field.clear()
                self.search()

        def failed(traceback: str) -> None:
            """Show the actionable local tool or video error without a second dialog."""
            if not self.closed:
                self.status.setText(traceback.strip().splitlines()[-1])

        def finished() -> None:
            """Restore action availability after the worker has exited."""
            self.transcription = None
            if not self.closed:
                if job.cancel.is_set():
                    self.status.setText("Transcription cancelled.")
                self.setup_button.setEnabled(setup_download_size() is not None)
                self.transcribe_button.setEnabled(True)
                self.model_button.setEnabled(True)
                self.cancel_transcription.hide()

        job.signals.progress.connect(self.status.setText)
        job.signals.result.connect(ready)
        job.signals.finished.connect(finished)
        self.run(job, failed)

    def copy_transcript(self) -> None:
        """Copy the selected video's full timestamped transcript as plain text."""
        photo_id = self.photo_id
        if photo_id is None:
            return

        def read(cancel: CancellationToken, progress: Callable[[str], None]) -> str:
            """Assemble the full timestamped copy off the GUI thread."""
            return "\n".join(
                f"{transcript_time(line.start_ms)}  {line.text}"
                for line in self.service.lines("", photo_id, limit=None)
            )

        def ready(text: str) -> None:
            """Place a completed transcript on the clipboard only while requested."""
            if not self.closed:
                if text:
                    QApplication.clipboard().setText(text)
                self.status.setText("Transcript copied." if text else "No transcript to copy.")

        def failed(_: str) -> None:
            """Report a read failure for the requested full transcript."""
            if not self.closed:
                self.status.setText("Could not copy the transcript.")

        job = Job(read)
        job.signals.result.connect(ready)
        self.run(job, failed)

    def cancel_job(self) -> None:
        """Stop the active setup or transcription while keeping completed work available."""
        job = self.setup_job or self.transcription
        if job is not None:
            job.cancel.set()
            self.cancel_transcription.setEnabled(False)
            self.status.setText(
                "Cancelling download…"
                if self.setup_job is not None
                else "Cancelling transcription…"
            )

    def cancel_jobs(self, _result: int) -> None:
        """Stop active work and suppress late results when leaving the dialog."""
        self.closed = True
        for job in self.jobs:
            job.cancel.set()
