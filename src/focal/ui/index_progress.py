"""Display phase and checked-photo progress for one local AI worker."""

from PySide6.QtCore import Slot
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QWidget

from focal.core.jobs import Job


class IndexProgress(QWidget):
    """Show measurable photo work and use an activity indicator for other phases."""

    def __init__(self, name: str) -> None:
        """Create a hidden progress row with a distinct name for each pipeline."""
        super().__init__()
        self.name = name
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel()
        self.bar = QProgressBar()
        self.bar.setAccessibleName(f"{name} indexing progress")
        self.bar.setFormat("%v / %m photos")
        layout.addWidget(self.label)
        layout.addWidget(self.bar, 1)
        self.hide()

    @Slot(object)
    def track(self, job: Job) -> None:
        """Show progress until this serialized worker finishes, fails, or cancels."""
        self.update_progress("Preparing", 0, 0)
        job.signals.indexing.connect(self.update_progress)
        job.signals.finished.connect(self.hide)
        self.show()

    @Slot(str, int, int)
    def update_progress(self, phase: str, checked: int, total: int) -> None:
        """Update the phase label and checked count on the GUI thread."""
        self.label.setText(f"{self.name} · {phase}")
        self.bar.setRange(0, max(checked, total))
        self.bar.setValue(checked)
