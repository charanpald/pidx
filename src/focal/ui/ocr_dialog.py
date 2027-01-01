"""Present OCR for one photo or index Documents and screenshots in the background."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from focal.ai.ocr import OCR_INSTALL_HINT, tesseract_available
from focal.core.jobs import Job
from focal.services.ocr import OCRBatchResult, OCRService


class OCRDialog(QDialog):
    """Expose cancellable local text recognition and a way to search its saved results."""

    searchRequested = Signal()

    def __init__(
        self,
        service: OCRService,
        submit: Callable[[Job, Callable[[str], None]], None],
        parent: QWidget,
        photo_id: int | None = None,
    ) -> None:
        """Build the batch or single-image workflow around a shared worker queue."""
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(
            "Recognized text" if photo_id is not None else "Documents and screenshots"
        )
        self.service, self.submit, self.photo_id = service, submit, photo_id
        self.available = tesseract_available()
        self.job: Job | None = None
        self.closing = False
        layout = QVBoxLayout(self)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setAccessibleName("Recognized text")
        self.text.setVisible(photo_id is not None)
        layout.addWidget(self.text, 1)
        if photo_id is not None:
            self.resize(620, 400)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.start_button = QPushButton("Index text" if photo_id is None else "Recognize text")
        self.start_button.clicked.connect(self.start)
        buttons.addButton(self.start_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.stop_button = QPushButton("Cancel recognition")
        self.stop_button.clicked.connect(self.stop)
        buttons.addButton(self.stop_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.copy_button = QPushButton("Copy text")
        self.copy_button.clicked.connect(self.copy_text)
        buttons.addButton(self.copy_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.copy_button.setVisible(photo_id is not None)
        search_button = QPushButton("Search recognized text…")
        search_button.clicked.connect(self.search)
        buttons.addButton(search_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.search_button = search_button
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.update_controls()
        if photo_id is None:
            self.status.setText(
                "Index English text from Documents and screenshots on this device."
                if self.available
                else OCR_INSTALL_HINT
            )
        else:
            self.status.setText("Loading recognized text…")
            job = Job(lambda cancel, progress: self.service.saved_text(photo_id))
            job.signals.result.connect(self.show_text)
            self.run(job)

    def update_controls(self) -> None:
        """Enable only actions that are meaningful for the current worker state."""
        self.start_button.setEnabled(self.available and self.job is None)
        self.stop_button.setVisible(self.job is not None)
        self.stop_button.setEnabled(self.job is not None and not self.job.cancel.is_set())
        self.copy_button.setEnabled(bool(self.text.toPlainText()))
        self.search_button.setEnabled(self.job is None)

    def run(self, job: Job) -> None:
        """Retain the current worker and finish pending dialog closure safely."""
        self.job = job
        self.update_controls()

        def failed(message: str) -> None:
            """Show a local engine or file error while retaining saved results."""
            if not self.closing:
                self.status.setText(message.strip().splitlines()[-1])

        def finished() -> None:
            """Release controls after work or finish closing the dialog."""
            self.job = None
            if self.closing:
                super(OCRDialog, self).reject()
                return
            self.update_controls()

        job.signals.progress.connect(self.status.setText)
        job.signals.finished.connect(finished)
        self.submit(job, failed)

    def show_text(self, text: str | None) -> None:
        """Display saved OCR as plain text, distinguishing blank and unindexed photos."""
        if self.closing:
            return
        if self.job is not None and self.job.cancel.is_set():
            self.status.setText("Text recognition cancelled.")
            return
        self.text.setPlainText(text or "")
        if text is None and not self.available:
            self.status.setText(OCR_INSTALL_HINT)
        elif text is None:
            self.status.setText("This image has no saved OCR result.")
        else:
            self.status.setText(
                "Recognized text is searchable." if text else "No text recognized in this image."
            )

    def show_batch(self, result: OCRBatchResult) -> None:
        """Report the indexed and reusable results from a completed or cancelled batch."""
        if self.closing:
            return
        if not result.cancelled and not (result.indexed or result.reused or result.failed):
            self.status.setText("No Documents or screenshots are available to index.")
            return
        summary = f"{result.indexed:,} indexed, {result.reused:,} already current, {result.failed:,} failed."
        self.status.setText(f"Cancelled. {summary}" if result.cancelled else summary)

    def start(self) -> None:
        """Start explicit single-image OCR or the Documents and screenshots pass."""
        if not self.available or self.job is not None:
            return
        self.status.setText("Preparing local text recognition…")
        photo_id = self.photo_id
        if photo_id is None:
            job = Job(self.service.index_documents)
            job.signals.result.connect(self.show_batch)
        else:
            job = Job(lambda cancel, progress: self.service.recognize_photo(photo_id, cancel))
            job.signals.result.connect(self.show_text)
        self.run(job)

    def stop(self) -> None:
        """Cancel the current operation after preserving completed results."""
        if self.job is not None:
            self.job.cancel.set()
            self.stop_button.setEnabled(False)
            self.status.setText("Cancelling text recognition…")

    def copy_text(self) -> None:
        """Copy the displayed OCR text to the local clipboard."""
        QApplication.clipboard().setText(self.text.toPlainText())

    def search(self) -> None:
        """Close the dialog and navigate to the OCR text field in Search."""
        if self.job is None:
            self.accept()
            self.searchRequested.emit()

    def reject(self) -> None:
        """Cancel active work and wait for the worker before closing."""
        if self.job is None:
            super().reject()
        else:
            self.closing = True
            self.stop()

    def closeEvent(self, event: QCloseEvent) -> None:
        """Defer deletion while recognized text or worker signals can still arrive."""
        if self.job is None:
            super().closeEvent(event)
        else:
            self.reject()
            event.ignore()
