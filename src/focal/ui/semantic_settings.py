"""Configure paired local encoders and explicit checkpoint installations."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import replace
from pathlib import Path

from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from focal.ai.embeddings import ARCHITECTURES, SemanticConfig
from focal.ai.model_catalog import CheckpointManager, DownloadProgress
from focal.core.jobs import Job


class SemanticSettings(QDialog):
    """Select paired local encoders and review checkpoint and tagging settings."""

    def __init__(
        self,
        config: SemanticConfig,
        managers: tuple[CheckpointManager, ...],
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        """Build paired-encoder and tagging preferences around an explicit checkpoint manager."""
        super().__init__(parent)
        self.config, self.managers = config, managers
        self.jobs: set[Job] = set()
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.closing = False
        self.download_job: Job | None = None
        self.generation = 0
        self.setWindowTitle("Local semantic search")
        self.resize(740, 640)
        layout = QVBoxLayout(self)
        note = QLabel(
            "Search images with concepts such as ‘dogs on a beach’. Models run locally. "
            "Similarity scores are relevance estimates; review AI tag suggestions."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        layout.addLayout(form)
        self.enabled = QCheckBox("Enable local semantic search and indexing")
        self.enabled.setChecked(config.enabled)
        form.addRow(self.enabled)
        self.choice = QComboBox()
        for manager in managers:
            artifact = manager.artifact
            self.choice.addItem(f"{artifact.label} · {artifact.size / 1024**2:,.0f} MiB")
        self.choice.addItem("Custom local checkpoint")
        selected = 0
        if config.checkpoint:
            selected = next(
                (
                    row
                    for row, manager in enumerate(managers)
                    if Path(config.checkpoint) == manager.path
                ),
                len(managers),
            )
        self.choice.setCurrentIndex(selected)
        form.addRow("Model", self.choice)
        self.architecture = QComboBox()
        self.architecture.addItems(ARCHITECTURES)
        self.architecture.setCurrentText(config.architecture)
        form.addRow("Architecture", self.architecture)
        row = QHBoxLayout()
        self.checkpoint = QLineEdit(config.checkpoint)
        self.browse = QPushButton("Browse…")
        self.browse.clicked.connect(self.choose_file)
        row.addWidget(self.checkpoint, 1)
        row.addWidget(self.browse)
        form.addRow("Safetensors file", row)
        self.license_link = QLabel()
        self.license_link.setOpenExternalLinks(True)
        self.license_link.setWordWrap(True)
        form.addRow(self.license_link)
        self.license_note = QLineEdit(config.license_note)
        form.addRow("License/source record", self.license_note)
        self.ack = QCheckBox("I reviewed the checkpoint license and model-card limitations")
        self.ack.setChecked(config.license_accepted)
        form.addRow(self.ack)
        row = QHBoxLayout()
        self.download_button = QPushButton("Download && use")
        self.download_button.clicked.connect(self.download)
        self.cancel_button = QPushButton("Cancel download")
        self.cancel_button.clicked.connect(self.cancel_download)
        row.addWidget(self.download_button)
        row.addWidget(self.cancel_button)
        form.addRow(row)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        form.addRow(self.progress)
        self.status = QLabel()
        self.status.setWordWrap(True)
        form.addRow(self.status)
        self.device = QComboBox()
        self.device.addItems(["CPU", "CUDA"])
        self.device.setCurrentText(config.device)
        form.addRow("Inference device", self.device)
        self.auto_tags = QCheckBox("Suggest tags during image indexing")
        self.auto_tags.setChecked(config.auto_tags)
        form.addRow(self.auto_tags)
        self.vocabulary = QPlainTextEdit(", ".join(config.vocabulary))
        self.vocabulary.setMaximumHeight(90)
        form.addRow("Tag vocabulary", self.vocabulary)
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(-1, 1)
        self.threshold.setSingleStep(0.01)
        self.threshold.setValue(config.tag_threshold)
        form.addRow("Tag cosine threshold", self.threshold)
        self.max_tags = QSpinBox()
        self.max_tags.setRange(1, 20)
        self.max_tags.setValue(config.max_tags)
        form.addRow("Maximum suggestions/photo", self.max_tags)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.previous_custom = self.selected_manager() is None
        self.custom_values = (config.architecture, config.checkpoint, config.license_note)
        self.choice.currentIndexChanged.connect(lambda _: self.selection_changed())
        self.checkpoint.textEdited.connect(lambda _: self.ack.setChecked(False))
        self.ack.toggled.connect(self.update_controls)
        self.selection_changed(initial=True)

    def selected_manager(self) -> CheckpointManager | None:
        """Return the selected downloadable preset, or None for a custom local file."""
        row = self.choice.currentIndex()
        return self.managers[row] if 0 <= row < len(self.managers) else None

    def selection_changed(self, initial: bool = False) -> None:
        """Invalidate stale installation results when the selected model changes."""
        if self.previous_custom and not initial:
            self.custom_values = (
                self.architecture.currentText(),
                self.checkpoint.text(),
                self.license_note.text(),
            )
        self.generation += 1
        generation = self.generation
        for job in self.jobs:
            job.cancel.set()
        manager = self.selected_manager()
        custom = manager is None
        self.previous_custom = custom
        if not initial:
            self.ack.setChecked(False)
        self.architecture.setEnabled(custom)
        self.checkpoint.setReadOnly(not custom)
        self.browse.setEnabled(custom)
        self.license_note.setReadOnly(not custom)
        self.download_button.setVisible(not custom)
        self.cancel_button.setVisible(not custom)
        if manager is not None:
            artifact = manager.artifact
            self.architecture.setCurrentText(artifact.architecture)
            self.license_link.setText(
                f"Model card lists MIT and usage limitations. "
                f'<a href="{artifact.license_url}">Review model card and terms</a>.'
            )
            self.license_note.setText("MIT; LAION OpenCLIP model card: " + artifact.license_url)
            self.checkpoint.clear()
            self.status.setText("Checking local checkpoint…")
            job = Job(lambda cancel, progress: manager.inspect(cancel))

            def ready(path: Path | None) -> None:
                """Apply a completed worker result only to the current view generation."""
                if generation != self.generation or self.closing:
                    return
                self.checkpoint.setText(str(path) if path else "")
                self.status.setText(
                    "Installed and verified; available offline."
                    if path
                    else "Not installed. Acknowledge the terms to download from Hugging Face."
                )

            job.signals.result.connect(ready)
            self.track(job)
        else:
            self.license_link.setText("Record the license and source for your local checkpoint.")
            architecture, checkpoint, license_note = self.custom_values
            self.architecture.setCurrentText(architecture)
            self.checkpoint.setText(checkpoint)
            self.license_note.setText(license_note)
            self.status.setText(
                "Choose matching native OpenCLIP safetensors weights; no implicit download."
            )
        self.update_controls()

    def track(self, job: Job) -> None:
        """Retain worker references and connect completion, failure, and UI-state handlers."""
        self.jobs.add(job)

        def failed(message: str) -> None:
            """Display the worker failure while retaining existing catalog data."""
            if not self.closing and not job.cancel.is_set():
                self.status.setText("Model setup failed. Retry or choose a local checkpoint.")
                QMessageBox.warning(self, "Semantic model", message.strip().splitlines()[-1])

        def finished() -> None:
            """Release completed worker state and update the available controls."""
            self.jobs.discard(job)
            if self.download_job is job:
                self.download_job = None
                self.progress.setVisible(False)
                if job.cancel.is_set() and not self.closing:
                    self.status.setText("Download cancelled; no partial model activated.")
            self.update_controls()
            if self.closing and not self.jobs:
                super(SemanticSettings, self).reject()

        job.signals.error.connect(failed)
        job.signals.finished.connect(finished)
        self.pool.start(job)
        self.update_controls()

    def update_controls(self) -> None:
        """Enable controls only when their required configuration and workers are ready."""
        busy = bool(self.jobs)
        self.choice.setEnabled(self.download_job is None and not self.closing)
        self.ack.setEnabled(self.download_job is None and not self.closing)
        self.enabled.setEnabled(self.download_job is None and not self.closing)
        self.download_button.setEnabled(
            self.selected_manager() is not None
            and not busy
            and self.ack.isChecked()
            and not self.closing
        )
        self.cancel_button.setEnabled(self.download_job is not None and not self.closing)
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(
            not busy and not self.closing
        )

    def choose_file(self) -> None:
        """Choose an existing local checkpoint without initiating a download."""
        path, _ = QFileDialog.getOpenFileName(
            self, "OpenCLIP checkpoint", "", "Safetensors (*.safetensors)"
        )
        if path:
            self.checkpoint.setText(path)
            self.ack.setChecked(False)

    def download(self) -> None:
        """Start an explicitly acknowledged model installation in a worker."""
        manager = self.selected_manager()
        if self.jobs or not self.ack.isChecked() or manager is None:
            return

        def execute(cancel: threading.Event, progress: Callable[[str], None]) -> Path | None:
            """Perform the requested cancellable operation in a background worker."""
            try:
                return manager.install(cancel, job.signals.detail.emit, license_accepted=True)
            except CancelledError:
                return None

        job = Job(execute)
        self.download_job = job
        job.signals.detail.connect(self.report)

        def ready(path: Path | None) -> None:
            """Apply a completed worker result only to the current view generation."""
            if path is not None and not self.closing:
                self.checkpoint.setText(str(path))
                self.enabled.setChecked(True)
                self.status.setText("Installed and verified. Save to use this model.")

        job.signals.result.connect(ready)
        self.track(job)

    def report(self, event: DownloadProgress) -> None:
        """Publish progress without changing the operation outcome."""
        if self.closing:
            return
        self.progress.setVisible(True)
        self.progress.setRange(0, 100 if event.total else 0)
        if event.total:
            self.progress.setValue(int(100 * event.received / event.total))
        self.status.setText(
            f"{event.stage}: {event.received / 1024**2:.1f} / {event.total / 1024**2:.1f} MiB"
        )

    def cancel_download(self) -> None:
        """Cancel the current checkpoint installation after its next cancellation boundary."""
        if self.download_job:
            self.download_job.cancel.set()
            self.status.setText("Cancelling download…")

    def accept(self) -> None:
        """Validate and save the selected configuration before accepting the dialog."""
        if self.jobs:
            return
        vocabulary = tuple(
            s.strip()
            for s in self.vocabulary.toPlainText().replace("\n", ",").split(",")
            if s.strip()
        )
        config = replace(
            self.config,
            enabled=self.enabled.isChecked(),
            architecture=self.architecture.currentText(),
            checkpoint=self.checkpoint.text().strip(),
            license_accepted=self.ack.isChecked(),
            license_note=self.license_note.text().strip(),
            device=self.device.currentText(),
            auto_tags=self.auto_tags.isChecked(),
            vocabulary=vocabulary,
            tag_threshold=self.threshold.value(),
            max_tags=self.max_tags.value(),
        )
        if config.enabled and (
            not config.checkpoint or not config.license_accepted or not config.license_note
        ):
            QMessageBox.warning(
                self, "Semantic setup", "Choose/install a checkpoint and acknowledge its license."
            )
            return
        try:
            replace(config, enabled=False).validate()
        except ValueError as error:
            QMessageBox.warning(self, "Semantic setup", str(error))
            return
        self.config = config
        super().accept()

    def reject(self) -> None:
        """Cancel dialog work and wait until workers can release their references safely."""
        if self.jobs:
            self.closing = True
            for job in self.jobs:
                job.cancel.set()
            self.update_controls()
            return
        super().reject()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Defer closing until referenced background jobs have finished safely."""
        if self.jobs:
            self.reject()
            event.ignore()
        else:
            super().closeEvent(event)
