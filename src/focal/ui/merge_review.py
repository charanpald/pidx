"""Compare possible duplicate people in a single, cancellable review dialog."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from focal.ai.faces import MergeSuggestion


class MergeReviewDialog(QDialog):
    """Display one candidate at a time and emit only explicit review decisions."""

    decisionRequested = Signal(bool)
    skipRequested = Signal()

    def __init__(self, parent: QWidget) -> None:
        """Create reusable preview slots and a Cancel button available during background work."""
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Review possible merges")
        layout = QVBoxLayout(self)
        self.question = QLabel("Do these groups show the same person?")
        self.question.setProperty("role", "sectionHeading")
        layout.addWidget(self.question)
        cards = QHBoxLayout()
        self.portraits: list[QLabel] = []
        self.names: list[QLabel] = []
        for _ in range(2):
            column = QVBoxLayout()
            portrait = QLabel()
            portrait.setAlignment(Qt.AlignmentFlag.AlignCenter)
            portrait.setMinimumSize(160, 160)
            name = QLabel()
            name.setTextFormat(Qt.TextFormat.PlainText)
            name.setAlignment(Qt.AlignmentFlag.AlignCenter)
            name.setWordWrap(True)
            self.portraits.append(portrait)
            self.names.append(name)
            column.addWidget(portrait)
            column.addWidget(name)
            cards.addLayout(column, 1)
        layout.addLayout(cards)
        self.note = QLabel()
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        role = QDialogButtonBox.ButtonRole.ActionRole
        self.merge_button = buttons.addButton("Merge groups", role)
        self.merge_button.clicked.connect(lambda: self.decisionRequested.emit(True))
        self.separate_button = buttons.addButton("Keep separate", role)
        self.separate_button.clicked.connect(lambda: self.decisionRequested.emit(False))
        self.skip_button = buttons.addButton("Skip", role)
        self.skip_button.clicked.connect(self.skipRequested)
        self.cancel_button = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.show_pending("Looking for possible merges…")

    def show_pending(self, message: str) -> None:
        """Clear the old pair and prevent further decisions while the worker runs."""
        self.note.setText(message)
        for label in (*self.portraits, *self.names):
            label.clear()
            label.setAccessibleName("")
        self.merge_button.setEnabled(False)
        self.separate_button.setEnabled(False)
        self.skip_button.hide()
        self.cancel_button.setDefault(True)
        self.cancel_button.setFocus()

    def show_suggestion(
        self, suggestion: MergeSuggestion, source_crop: QImage, target_crop: QImage
    ) -> None:
        """Replace the previews and enable decisions only when both crops are available."""
        for index, (example, crop) in enumerate(
            ((suggestion.source, source_crop), (suggestion.target, target_crop))
        ):
            name = example.name or f"Person {example.person_id}"
            portrait = self.portraits[index]
            portrait.setAccessibleName(f"Example face for {name}")
            self.names[index].setText(name)
            if crop.isNull():
                portrait.setText("Preview unavailable")
            else:
                portrait.setPixmap(
                    QPixmap.fromImage(
                        crop.scaled(
                            160,
                            160,
                            Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.SmoothTransformation,
                        )
                    )
                )
        can_review = not source_crop.isNull() and not target_crop.isNull()
        self.merge_button.setEnabled(can_review)
        self.separate_button.setEnabled(can_review)
        self.skip_button.setVisible(not can_review)
        self.note.setText(
            f"Merging keeps the group for {self.names[1].text()}."
            if can_review
            else "A preview is unavailable. You can skip this pair and continue."
        )

    def show_end(self, message: str) -> None:
        """Keep the outcome visible until the reviewer closes the dialog."""
        self.show_pending(message)
        self.question.hide()
        for label in (*self.portraits, *self.names):
            label.hide()
        self.merge_button.hide()
        self.separate_button.hide()
        self.cancel_button.setText("Close")
