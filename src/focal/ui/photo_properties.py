"""Show the original's indexed file details and embedded photo metadata."""

from __future__ import annotations

import json

from PySide6.QtCore import QDateTime, QLocale, Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QPlainTextEdit,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from focal.database.store import Photo


class PhotoProperties(QDialog):
    """Display a read-only catalog snapshot for the selected original."""

    def __init__(self, photo: Photo, parent: QWidget) -> None:
        """Present selectable properties and EXIF without reopening or decoding the photo."""
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("File properties")
        self.resize(660, 420)
        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        layout.addWidget(tabs, 1)

        details = QWidget()
        form = QFormLayout(details)
        locale = QLocale()
        modified = QDateTime.fromMSecsSinceEpoch(photo.mtime_ns // 1_000_000)
        for label, value in (
            ("Name", photo.filename),
            ("Path", photo.path),
            ("Size", f"{locale.toString(photo.size)} bytes"),
            ("Dimensions", f"{photo.width} × {photo.height} pixels"),
            ("Modified", locale.toString(modified, QLocale.FormatType.ShortFormat)),
        ):
            field = QLabel(value)
            field.setTextFormat(Qt.TextFormat.PlainText)
            field.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            field.setWordWrap(True)
            form.addRow(label, field)
        tabs.addTab(details, "File")

        try:
            metadata = json.loads(photo.metadata_json)
        except (ValueError, TypeError):
            metadata = {}
        entries = (
            [
                f"{key}: {value}"
                for key, value in sorted(metadata.items())
                if key != "CaptureDateSource"
            ]
            if isinstance(metadata, dict)
            else []
        )
        exif = QPlainTextEdit("\n".join(entries) or "No embedded metadata was indexed.")
        exif.setAccessibleName("Indexed EXIF and metadata")
        exif.setReadOnly(True)
        tabs.addTab(exif, "EXIF and metadata")
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
