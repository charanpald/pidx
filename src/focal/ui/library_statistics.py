"""Present aggregate counts and indexed file size from a catalog snapshot."""

from PySide6.QtCore import QLocale, Qt, Slot
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QLabel, QVBoxLayout, QWidget

from focal.services.library import LibraryStatistics


class LibraryStatisticsDialog(QDialog):
    """Show library-wide statistics or the status of the background query."""

    def __init__(self, parent: QWidget) -> None:
        """Start with a loading message and allow closing while the query runs."""
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Library Statistics")
        self.setMinimumWidth(320)
        layout = QVBoxLayout(self)
        self.status = QLabel("Loading library statistics…")
        layout.addWidget(self.status)
        self.details = QWidget()
        self.form = QFormLayout(self.details)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.details.hide()
        layout.addWidget(self.details)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @Slot(object)
    def show_statistics(self, statistics: LibraryStatistics) -> None:
        """Replace the loading message with localized counts and original file size."""
        locale = QLocale()
        for label, value in (
            ("Available photos", locale.toString(statistics.photos)),
            ("Available videos", locale.toString(statistics.videos)),
            ("Favorites", locale.toString(statistics.favorites)),
            (
                "Indexed size of available originals",
                locale.formattedDataSize(statistics.indexed_bytes),
            ),
            ("Library folders", locale.toString(statistics.folders)),
            ("Albums", locale.toString(statistics.albums)),
            ("Missing originals outside Trash", locale.toString(statistics.missing)),
            ("Items in Trash", locale.toString(statistics.trashed)),
        ):
            field = QLabel(value)
            field.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.form.addRow(label, field)
        self.status.hide()
        self.details.show()
        self.adjustSize()

    @Slot(str)
    def show_error(self, _traceback: str) -> None:
        """Report a query failure in the dialog while the worker logs technical details."""
        self.status.setText("Could not load library statistics.")
        self.adjustSize()
