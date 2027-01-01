"""Configure explicit local face models and acknowledged preset installations."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import replace
from pathlib import Path

from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import Qt, QThreadPool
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
    QProgressBar,
    QPushButton,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from focal.ai.model_catalog import (
    CATALOG,
    MODEL_GUIDE,
    PRESETS,
    DownloadProgress,
    InstalledModel,
    ModelManager,
)
from focal.ai.models import FaceConfig
from focal.core.jobs import Job


class FaceSettings(QDialog):
    """Preset setup with explicit background downloads; custom local files remain supported."""

    def __init__(
        self,
        config: FaceConfig,
        parent: QtWidgets.QWidget | None = None,
        manager: ModelManager | None = None,
    ) -> None:
        """Build licensed local-weight setup around explicit settings and an injected downloader."""
        super().__init__(parent)
        self.config = config
        data = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local/share")))
        if not data.is_absolute():
            data = Path.home() / ".local/share"
        self.manager = manager or ModelManager(data / "focal/models")
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.jobs: set[Job] = set()
        self.install_job: Job | None = None
        self.generation = 0
        self.closing = False
        self.ready: InstalledModel | None = None
        self.custom_paths = (config.detector, config.recognizer)
        self.previous_choice = "custom"
        self.setWindowTitle("Local face recognition")
        self.resize(740, 480)
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        heading = QLabel("Choose a face model")
        heading.setProperty("role", "pageHeading")
        layout.addWidget(heading)
        note = QLabel(
            "Choose a model, acknowledge its license, then download and use it. "
            "Downloads need internet access; face recognition runs locally afterward. "
            "Photos and face embeddings are never uploaded."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        layout.addLayout(form)
        self.enabled = QCheckBox("Enable local face recognition")
        self.enabled.setChecked(config.enabled)
        form.addRow(self.enabled)
        self.minimum_faces = QSpinBox()
        self.minimum_faces.setRange(1, 10000)
        self.minimum_faces.setValue(config.minimum_faces)
        self.minimum_faces.setToolTip(
            "Ignore automatic people groups with fewer detections. "
            "Named and manually confirmed people are retained. Set to 1 to show every group."
        )
        form.addRow("Minimum faces per person", self.minimum_faces)
        self.selector = QComboBox()
        for preset in PRESETS:
            self.selector.addItem(f"{preset.title} · {preset.size_label} download", preset.id)
        self.selector.addItem("Custom · Use my own ONNX files", "custom")
        chosen = config.preset if config.preset in CATALOG else "custom"
        if chosen == "custom" and not config.detector and not config.recognizer:
            chosen = PRESETS[0].id
        self.selector.setCurrentIndex(self.selector.findData(chosen))
        form.addRow("Face model", self.selector)
        self.description = QLabel()
        self.description.setWordWrap(True)
        form.addRow(self.description)
        self.license_label = QLabel()
        self.license_label.setWordWrap(True)
        self.license_label.setOpenExternalLinks(True)
        form.addRow(self.license_label)
        self.custom_group = QWidget()
        custom_form = QFormLayout(self.custom_group)
        custom_form.setContentsMargins(0, 0, 0, 0)
        self.detector = self.path_row(custom_form, "Detector ONNX", config.detector)
        self.recognizer = self.path_row(custom_form, "Recognizer ONNX", config.recognizer)
        form.addRow(self.custom_group)
        self.license_note = QLineEdit(config.license_note)
        self.license_note.setPlaceholderText("Model source, license names and permitted use")
        self.license_note_label = QLabel("Model license record")
        form.addRow(self.license_note_label, self.license_note)
        self.license_ack = QCheckBox(
            "I reviewed the model-weight licenses and my intended use is permitted"
        )
        self.license_ack.setChecked(config.license_accepted)
        form.addRow(self.license_ack)
        download_row = QHBoxLayout()
        self.download_button = QPushButton("Download && use")
        self.download_button.clicked.connect(self.download)
        download_row.addWidget(self.download_button)
        self.cancel_download = QPushButton("Cancel download")
        self.cancel_download.clicked.connect(self.cancel_install)
        download_row.addWidget(self.cancel_download)
        form.addRow(download_row)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        form.addRow(self.progress)
        self.status = QLabel()
        self.status.setWordWrap(True)
        form.addRow(self.status)
        self.advanced_toggle = QToolButton()
        self.advanced_toggle.setText("Advanced settings")
        self.advanced_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.advanced_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.advanced_toggle.setCheckable(True)
        form.addRow(self.advanced_toggle)
        self.advanced_group = QWidget()
        advanced_form = QFormLayout(self.advanced_group)
        advanced_form.setContentsMargins(0, 0, 0, 0)
        self.advanced_group.setVisible(False)
        self.advanced_toggle.toggled.connect(self.advanced_group.setVisible)
        self.advanced_toggle.toggled.connect(
            lambda checked: self.advanced_toggle.setArrowType(
                Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow
            )
        )
        form.addRow(self.advanced_group)
        self.device = QComboBox()
        self.device.addItems(["CPU", "CUDA"])
        self.device.setCurrentText(config.device)
        advanced_form.addRow("Inference device", self.device)
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0.1, 0.99)
        self.threshold.setSingleStep(0.01)
        self.threshold.setValue(config.similarity)
        self.threshold.setToolTip(
            "Higher values require a closer facial match and can create more separate groups."
        )
        advanced_form.addRow("Face matching strictness", self.threshold)
        self.detection = QDoubleSpinBox()
        self.detection.setRange(0.1, 0.99)
        self.detection.setSingleStep(0.05)
        self.detection.setValue(config.detection_threshold)
        advanced_form.addRow("Detection confidence", self.detection)
        self.small_face_detection = QCheckBox("Small-face detection (slower)")
        self.small_face_detection.setChecked(config.small_face_detection)
        self.small_face_detection.setToolTip(
            "Check overlapping regions for distant faces in large photos. "
            "Changing this option reindexes faces and archives the previous detections."
        )
        advanced_form.addRow(self.small_face_detection)
        self.detector.textEdited.connect(lambda _: self.license_ack.setChecked(False))
        self.recognizer.textEdited.connect(lambda _: self.license_ack.setChecked(False))
        self.license_ack.toggled.connect(self.update_controls)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addStretch(1)
        layout.addWidget(self.buttons)
        self.selector.currentIndexChanged.connect(lambda _: self.selection_changed())
        self.selection_changed(initial=True)

    def selection_changed(self, initial: bool = False) -> None:
        """Invalidate stale installation results when the selected model changes."""
        if self.previous_choice == "custom":
            self.custom_paths = (self.detector.text(), self.recognizer.text())
        self.generation += 1
        for job in self.jobs:
            job.cancel.set()
        self.ready = None
        choice = self.selector.currentData()
        self.previous_choice = choice
        if not initial or choice != self.config.preset:
            self.license_ack.setChecked(False)
        custom = choice == "custom"
        self.custom_group.setVisible(custom)
        self.download_button.setVisible(not custom)
        self.cancel_download.setVisible(not custom)
        self.license_note.setReadOnly(not custom)
        self.license_note.setVisible(custom)
        self.license_note_label.setVisible(custom)
        self.progress.setVisible(False)
        if custom:
            self.description.setText(
                "Use an InsightFace-compatible five-landmark detector and ArcFace recognizer."
            )
            self.license_label.setText(
                f'Model licenses apply separately. <a href="{MODEL_GUIDE}">Model guide</a>'
            )
            self.detector.setText(self.custom_paths[0])
            self.recognizer.setText(self.custom_paths[1])
            self.license_note.setText(
                self.config.license_note if self.config.preset == "custom" else ""
            )
            self.status.setText("Choose existing local ONNX files. No download is required.")
        else:
            preset = CATALOG[choice]
            self.description.setText(f"{preset.description}\nDownload size: {preset.size_label}.")
            detector_terms = (
                f' <a href="{preset.detector_license_url}">Detector terms</a>'
                if preset.detector_license_url
                else ""
            )
            self.license_label.setText(
                f'{preset.license_notice} <a href="{preset.license_url}">Read upstream terms</a>'
                f"{detector_terms}"
            )
            self.license_note.setText(
                f"{preset.id}; {preset.license_notice} {preset.license_url} {preset.detector_license_url}".strip()
            )
            self.detector.clear()
            self.recognizer.clear()
            self.status.setText("Checking local installation…")
            generation = self.generation
            job = Job(lambda cancel, progress: self.manager.inspect(choice, cancel))

            def ready(result: InstalledModel | None) -> None:
                """Apply a completed worker result only to the current view generation."""
                if generation == self.generation and not self.closing:
                    self.ready = result
                    if result is None:
                        self.status.setText(
                            "Not installed or needs repair. Acknowledge the license to download."
                        )
                    else:
                        self.set_paths(result)
                        self.status.setText(
                            "Installed and verified. This model is available offline."
                        )

            job.signals.result.connect(ready)
            self.track(job)
        self.update_controls()

    def set_paths(self, result: InstalledModel) -> None:
        """Apply the verified local detector and recognizer filenames to model setup."""
        self.detector.setText(str(result.detector))
        self.recognizer.setText(str(result.recognizer))

    def track(self, job: Job) -> None:
        """Retain worker references and connect completion, failure, and UI-state handlers."""
        self.jobs.add(job)

        def failed(message: str) -> None:
            """Display the worker failure while retaining existing catalog data."""
            if not job.cancel.is_set() and not self.closing:
                self.status.setText(
                    "Model setup failed. You can retry; the previous installation is retained."
                )
                QMessageBox.warning(self, "Model setup", message.strip().splitlines()[-1])

        def finished() -> None:
            """Release completed worker state and update the available controls."""
            self.jobs.discard(job)
            if self.install_job is job:
                self.install_job = None
                self.progress.setVisible(False)
                if job.cancel.is_set() and not self.closing:
                    self.status.setText(
                        "Download cancelled. No partial installation was activated."
                    )
            self.update_controls()
            if self.closing and not self.jobs:
                super(FaceSettings, self).reject()

        job.signals.error.connect(failed)
        job.signals.finished.connect(finished)
        self.pool.start(job)
        self.update_controls()

    def update_controls(self) -> None:
        """Enable controls only when their required configuration and workers are ready."""
        downloading = self.install_job is not None
        custom = self.selector.currentData() == "custom"
        self.selector.setEnabled(not downloading and not self.closing)
        self.license_ack.setEnabled(not downloading and not self.closing)
        self.download_button.setText("Use installed model" if self.ready else "Download & use")
        self.download_button.setEnabled(
            not self.jobs and self.license_ack.isChecked() and not self.closing
        )
        self.cancel_download.setEnabled(downloading and not self.closing)
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(
            not self.jobs and not self.closing
        )
        if custom:
            self.cancel_download.setEnabled(False)

    def download_progress(self, detail: DownloadProgress) -> None:
        """Display the current verified preset installation stage and byte progress."""
        if self.closing:
            return
        self.progress.setVisible(True)
        if detail.stage == "Downloading" and detail.total:
            self.progress.setRange(0, 100)
            self.progress.setValue(min(100, int(100 * detail.received / detail.total)))
            self.status.setText(
                f"Downloading: {detail.received / 1024**2:.1f} / {detail.total / 1024**2:.1f} MiB"
            )
        else:
            self.progress.setRange(0, 0)
            self.status.setText(detail.stage + "…")

    def download(self) -> None:
        """Start an explicitly acknowledged model installation in a worker."""
        choice = self.selector.currentData()
        if choice not in CATALOG or self.jobs or not self.license_ack.isChecked():
            return
        if self.ready is not None:
            self.set_paths(self.ready)
            self.enabled.setChecked(True)
            self.status.setText("Model selected. Save to apply these settings.")
            return
        generation = self.generation

        def install(
            cancel: threading.Event, progress: Callable[[str], None]
        ) -> InstalledModel | None:
            """Install explicitly acknowledged weights using verified staging and exclusive locking."""
            try:
                return self.manager.install(
                    choice, cancel, job.signals.detail.emit, license_accepted=True
                )
            except CancelledError:
                return None

        job = Job(install)
        self.install_job = job

        def ready(result: InstalledModel | None) -> None:
            """Apply a completed worker result only to the current view generation."""
            if generation != self.generation or self.closing:
                return
            if result is None:
                self.status.setText("Download cancelled. No partial installation was activated.")
                return
            self.ready = result
            self.set_paths(result)
            self.enabled.setChecked(True)
            self.status.setText("Installed and verified. Save to use this model offline.")

        job.signals.result.connect(ready)
        job.signals.detail.connect(self.download_progress)
        self.track(job)

    def cancel_install(self) -> None:
        """Cancel the current preset installation while preserving valid installed weights."""
        if self.install_job:
            self.install_job.cancel.set()
            self.status.setText("Cancelling download…")

    def path_row(self, form: QFormLayout, label: str, value: str) -> QLineEdit:
        """Build a labeled local-file selector that invalidates stale license acknowledgement."""
        container = QWidget()
        row = QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)
        edit = QLineEdit(value)
        button = QPushButton("Browse…")

        def browse() -> None:
            """Capture the current immutable filter and ordering state for navigation."""
            filename, _ = QFileDialog.getOpenFileName(self, label, "", "ONNX models (*.onnx)")
            if filename:
                edit.setText(filename)
                self.license_ack.setChecked(False)

        button.clicked.connect(browse)
        row.addWidget(edit)
        row.addWidget(button)
        form.addRow(label, container)
        return edit

    def accept(self) -> None:
        """Validate and save the selected configuration before accepting the dialog."""
        if self.jobs:
            return
        note = self.license_note.text().strip()
        if self.enabled.isChecked():
            if not self.license_ack.isChecked() or not note:
                QMessageBox.warning(
                    self, "Review model licenses", "Acknowledge the selected model licenses first."
                )
                return
            if self.selector.currentData() != "custom" and self.ready is None:
                QMessageBox.warning(
                    self, "Model not installed", "Download this model before enabling recognition."
                )
                return
        self.config = replace(
            self.config,
            enabled=self.enabled.isChecked(),
            detector=self.detector.text().strip(),
            recognizer=self.recognizer.text().strip(),
            license_accepted=self.license_ack.isChecked(),
            license_note=note,
            similarity=self.threshold.value(),
            detection_threshold=self.detection.value(),
            device=self.device.currentText(),
            preset=self.selector.currentData(),
            minimum_faces=self.minimum_faces.value(),
            small_face_detection=self.small_face_detection.isChecked(),
        )
        super().accept()

    def reject(self) -> None:
        """Cancel dialog work and wait until workers can release their references safely."""
        if self.jobs:
            self.closing = True
            for job in self.jobs:
                job.cancel.set()
            self.status.setText("Cancelling model setup before closing…")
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
