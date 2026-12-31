"""Inline review controls for a person name that matches existing groups."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QWidget

from focal.ai.faces import PersonNameMatch


class PersonNameConflict(QWidget):
    """Choose a matching destination and explicitly approve or cancel the merge."""

    mergeRequested = Signal(int, int)

    def __init__(self) -> None:
        """Create a hidden review row with an accessible destination picker."""
        super().__init__()
        self.source_id: int | None = None
        layout = QHBoxLayout(self)
        label = QLabel("Merge into matching group")
        self.destination = QComboBox()
        self.destination.setAccessibleName("Matching person group")
        label.setBuddy(self.destination)
        self.merge_button = QPushButton("Merge groups")
        self.merge_button.clicked.connect(self.confirm)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.dismiss)
        layout.addWidget(label)
        layout.addWidget(self.destination, 1)
        layout.addWidget(self.merge_button)
        layout.addWidget(self.cancel_button)
        self.hide()

    def show_matches(self, source_id: int, matches: list[PersonNameMatch]) -> None:
        """Offer only the destinations that matched the submitted name."""
        self.source_id = source_id
        self.destination.clear()
        for match in matches:
            hidden = ", hidden" if match.hidden else ""
            self.destination.addItem(f"{match.name} (person ID {match.id}{hidden})", match.id)
        self.show()
        self.cancel_button.setFocus()

    def dismiss(self) -> None:
        """Discard the pending merge without editing either group."""
        self.source_id = None
        self.hide()

    def confirm(self) -> None:
        """Submit the displayed source and selected destination for a serialized merge."""
        if self.source_id is not None and self.destination.currentIndex() >= 0:
            source_id = self.source_id
            target_id = self.destination.currentData()
            self.dismiss()
            self.mergeRequested.emit(source_id, target_id)
