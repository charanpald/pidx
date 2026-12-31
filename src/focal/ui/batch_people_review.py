"""Review several possible duplicates of one person before saving decisions together."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from focal.ai.faces import MergeExample, MergeSuggestion, batch_merge_destination

BATCH_SIZE = 12
BatchPreview = tuple[MergeSuggestion, QImage, QImage]


class BatchPeopleReviewDialog(QDialog):
    """Show dated examples and stage per-group choices until the reviewer applies them."""

    applyRequested = Signal()
    skipRequested = Signal()

    def __init__(self, parent: QWidget) -> None:
        """Create a scrollable comparison with an explicit Cancel and save action."""
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Batch People review")
        self.resize(680, 620)
        self.person_id = 0
        self.choices: list[tuple[MergeSuggestion, QComboBox]] = []
        self.has_more = False
        layout = QVBoxLayout(self)
        self.heading = QLabel()
        self.heading.setTextFormat(Qt.TextFormat.PlainText)
        self.heading.setProperty("role", "sectionHeading")
        self.heading.setWordWrap(True)
        layout.addWidget(self.heading)
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        layout.addWidget(self.scroll_area, 1)
        self.note = QLabel()
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        role = QDialogButtonBox.ButtonRole.ActionRole
        self.apply_button = buttons.addButton("Apply decisions", role)
        self.apply_button.clicked.connect(self.applyRequested)
        self.skip_button = buttons.addButton("Skip this batch", role)
        self.skip_button.clicked.connect(self.skipRequested)
        self.cancel_button = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        self.cancel_button.setDefault(True)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.set_busy("Looking for possible matches…")

    @staticmethod
    def _example(example: MergeExample, crop: QImage) -> QWidget:
        """Display one local face crop with the date of its source photo."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        name = example.name or f"Person {example.person_id}"
        portrait = QLabel("Preview unavailable")
        portrait.setAccessibleName(f"Example face for {name}")
        portrait.setAlignment(Qt.AlignmentFlag.AlignCenter)
        portrait.setMinimumSize(84, 84)
        if not crop.isNull():
            portrait.setPixmap(
                QPixmap.fromImage(
                    crop.scaled(
                        84,
                        84,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
            )
        date = example.capture[:10].replace(":", "-") or "Date unavailable"
        caption = QLabel(f"{name}\n{date}")
        caption.setTextFormat(Qt.TextFormat.PlainText)
        caption.setWordWrap(True)
        caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(portrait)
        layout.addWidget(caption)
        return widget

    def show_batch(self, person_id: int, previews: list[BatchPreview], has_more: bool) -> None:
        """Replace the batch and default every candidate to leaving its group untouched."""
        self.person_id, self.has_more = person_id, has_more
        self.choices.clear()
        rows = QWidget()
        layout = QVBoxLayout(rows)
        for suggestion, source_crop, target_crop in previews:
            other = suggestion.other(person_id)
            anchor, anchor_crop, other_crop = (
                (suggestion.source, source_crop, target_crop)
                if suggestion.source.person_id == person_id
                else (suggestion.target, target_crop, source_crop)
            )
            self.heading.setText(f"Possible matches for {anchor.name or f'Person {person_id}'}")
            row = QHBoxLayout()
            row.addWidget(self._example(anchor, anchor_crop), 1)
            row.addWidget(self._example(other, other_crop), 1)
            choice = QComboBox()
            choice.setAccessibleName(f"Decision for {other.name or f'Person {other.person_id}'}")
            choice.addItem("Leave for later", None)
            choice.addItem("Merge", True)
            choice.addItem("Keep separate", False)
            choice.setEnabled(not anchor_crop.isNull() and not other_crop.isNull())
            choice.currentIndexChanged.connect(self.update_actions)
            row.addWidget(choice)
            self.choices.append((suggestion, choice))
            layout.addLayout(row)
        layout.addStretch(1)
        self.scroll_area.setWidget(rows)
        self.scroll_area.setEnabled(True)
        self.scroll_area.setVisible(bool(previews))
        self.heading.setVisible(bool(previews))
        self.skip_button.setVisible(has_more)
        self.cancel_button.setText("Cancel" if previews else "Close")
        self.update_actions()

    def decisions(self) -> list[tuple[MergeSuggestion, bool]]:
        """Return only rows for which the reviewer chose Merge or Keep separate."""
        return [
            (suggestion, merge)
            for suggestion, choice in self.choices
            if isinstance(merge := choice.currentData(), bool)
        ]

    def update_actions(self) -> None:
        """Summarize the staged choices and show which identity a merge would keep."""
        choices = self.decisions()
        merges = [suggestion for suggestion, merge in choices if merge]
        self.skip_button.setEnabled(self.has_more and not choices)
        try:
            destination_id = batch_merge_destination(self.person_id, merges)
        except ValueError as error:
            self.note.setText(str(error))
            self.apply_button.setEnabled(False)
            return
        self.apply_button.setEnabled(bool(choices))
        if merges:
            destination = next(
                example
                for pair in merges
                for example in (pair.source, pair.target)
                if example.person_id == destination_id
            )
            name = destination.name or f"Person {destination_id}"
            self.note.setText(f"Merging keeps the group for {name}.")
        elif not self.choices:
            self.note.setText("No more possible matches for this person.")
        else:
            self.note.setText("Choose a decision for each group you want to review.")

    def set_busy(self, message: str) -> None:
        """Freeze staged decisions until the current worker step completes."""
        self.scroll_area.setEnabled(False)
        self.apply_button.setEnabled(False)
        self.skip_button.setEnabled(False)
        self.note.setText(message)

    def show_error(self, message: str) -> None:
        """Keep staged choices available to revise if the batch could not be saved."""
        self.scroll_area.setEnabled(True)
        self.update_actions()
        self.note.setText(message)
