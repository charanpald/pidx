"""Generate and review one photo caption without writing to the original."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from focal.ai.captioning import caption_runtime_hint
from focal.core.jobs import Job
from focal.services.captions import CAPTION_LIMIT, Caption, CaptionService


class CaptionDialog(QDialog):
    """Keep an editable AI draft separate from the reviewed caption saved in the catalog."""

    def __init__(
        self,
        service: CaptionService,
        photo_id: int,
        submit: Callable[[Job, Callable[[str], None]], None],
        parent: QWidget,
    ) -> None:
        """Build the editor and read its current caption using the supplied worker queue."""
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Photo caption")
        self.resize(530, 280)
        self.service, self.photo_id, self.submit = service, photo_id, submit
        self.checksum: str | None = None
        self.saved: Caption | None = None
        self.generated: Caption | None = None
        self.model_ready = False
        self.runtime_hint = caption_runtime_hint()
        self.job: Job | None = None
        self.closing = False
        self.saved_successfully = False

        layout = QVBoxLayout(self)
        self.origin = QLabel("Caption")
        layout.addWidget(self.origin)
        self.editor = QPlainTextEdit()
        self.editor.setAccessibleName("Photo caption text")
        self.editor.textChanged.connect(self.update_controls)
        layout.addWidget(self.editor, 1)
        self.status = QLabel("Loading caption…")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        self.save_button = buttons.button(QDialogButtonBox.StandardButton.Save)
        self.generate_button = QPushButton("Generate draft")
        self.generate_button.clicked.connect(self.generate)
        buttons.addButton(self.generate_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.stop_button = QPushButton("Cancel generation")
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.hide()
        buttons.addButton(self.stop_button, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        def ready(result: tuple[tuple[str, Caption | None], bool]) -> None:
            """Show the reviewed caption and the available generation controls."""
            if self.closing:
                return
            (self.checksum, self.saved), self.model_ready = result
            if self.saved is not None:
                self.editor.setPlainText(self.saved.text)
            self.status.setText(
                self.runtime_hint
                or (
                    ""
                    if self.model_ready
                    else "Install BLIP Base in Settings → AI Models to generate captions."
                )
            )

        job = Job(lambda cancel, progress: (service.load(photo_id), service.manager.available()))
        job.signals.result.connect(ready)
        self.run(job)

    def current_caption(self) -> Caption:
        """Distinguish unedited AI wording, user edits to drafts, and written captions."""
        text = self.editor.toPlainText().strip()
        for caption in (self.generated, self.saved):
            if caption is not None and caption.text == text:
                return caption
        source = self.generated or self.saved
        if text and source and source.model_fingerprint:
            return Caption(text, source.model_fingerprint, edited=True)
        return Caption(text)

    def update_controls(self) -> None:
        """Label unedited AI text and enable only valid actions for the current snapshot."""
        ready = self.checksum is not None and self.job is None
        caption = self.current_caption()
        if len(caption.text) > CAPTION_LIMIT:
            self.origin.setText(f"Caption exceeds the {CAPTION_LIMIT:,}-character limit")
        elif caption.edited:
            self.origin.setText("Edited AI caption")
        else:
            self.origin.setText("AI-generated caption" if caption.model_fingerprint else "Caption")
        self.editor.setReadOnly(not ready)
        self.generate_button.setEnabled(ready and self.model_ready and not self.runtime_hint)
        self.save_button.setEnabled(
            ready and len(caption.text) <= CAPTION_LIMIT and caption != (self.saved or Caption(""))
        )

    def run(self, job: Job) -> None:
        """Keep controls stable until the catalog or inference worker finishes."""
        self.job = job
        self.update_controls()

        def failed(message: str) -> None:
            """Show the actionable error without discarding the editor contents."""
            if not self.closing:
                self.status.setText(message.strip().splitlines()[-1])

        def finished() -> None:
            """Release the worker, or close once its references have drained."""
            self.job = None
            self.stop_button.hide()
            if self.saved_successfully:
                self.accept()
                return
            if self.closing:
                super(CaptionDialog, self).reject()
                return
            self.update_controls()

        job.signals.progress.connect(self.status.setText)
        job.signals.finished.connect(finished)
        self.submit(job, failed)

    def generate(self) -> None:
        """Request one local draft while preserving any saved caption until review."""
        checksum = self.checksum
        if self.job is not None or checksum is None or not self.generate_button.isEnabled():
            return
        self.status.setText("Preparing caption model…")
        self.stop_button.setEnabled(True)
        self.stop_button.show()
        job = Job(
            lambda cancel, progress: self.service.draft(self.photo_id, checksum, cancel, progress)
        )

        def ready(caption: Caption | None) -> None:
            """Place a complete draft in the editor for review."""
            if self.closing:
                return
            if caption is None or job.cancel.is_set():
                self.status.setText("Caption generation cancelled.")
                return
            self.generated = caption
            self.editor.setPlainText(caption.text)
            self.status.setText("Review the draft before saving it to the catalog.")

        job.signals.result.connect(ready)
        self.run(job)

    def stop(self) -> None:
        """Stop generation at the next cancellation checkpoint."""
        if self.job is not None:
            self.job.cancel.set()
            self.stop_button.setEnabled(False)
            self.status.setText("Cancelling caption generation…")

    def save(self) -> None:
        """Save the reviewed text and close after its catalog transaction succeeds."""
        checksum, previous, caption = self.checksum, self.saved, self.current_caption()
        if self.job is not None or checksum is None or not self.save_button.isEnabled():
            return
        job = Job(
            lambda cancel, progress: self.service.save(self.photo_id, checksum, previous, caption)
        )

        def ready(_: object) -> None:
            """Record the committed caption so the editor can close when the job finishes."""
            self.saved_successfully = True

        job.signals.result.connect(ready)
        self.run(job)

    def reject(self) -> None:
        """Cancel pending reads or generation and defer disposal until it is safe."""
        if self.job is None:
            super().reject()
            return
        self.closing = True
        self.job.cancel.set()

    def closeEvent(self, event: QCloseEvent) -> None:
        """Keep the dialog alive while a worker still has pending Qt signals."""
        if self.job is None:
            super().closeEvent(event)
        else:
            self.reject()
            event.ignore()
