"""Names and focus affordances shared by native Qt views."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QAbstractButton, QComboBox, QLabel, QLineEdit, QWidget


def label_controls(root: QWidget) -> None:
    """Assign accessible names and keyboard focus affordances to native controls."""
    for widget in root.findChildren(QWidget):
        if widget.accessibleName():
            continue
        name = ""
        if isinstance(widget, QAbstractButton):
            name = widget.text().replace("&", "")
        elif isinstance(widget, QLineEdit):
            name = widget.placeholderText()
        if name:
            widget.setAccessibleName(name)
        if isinstance(widget, QAbstractButton):
            widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        if isinstance(widget, QComboBox) and not widget.accessibleName():
            widget.setAccessibleName("Choose an option")
    # Form-layout labels supply names to their buddy widgets through Qt accessibility.
    for label in root.findChildren(QLabel):
        buddy = label.buddy()
        if buddy is not None:
            buddy.setAccessibleName(label.text().replace("&", ""))


SHORTCUTS = (
    ("Add photo folder", "Ctrl+O"),
    ("Focus search", "Ctrl+F"),
    ("Settings", "Ctrl+,"),
    ("All Photos", "Alt+1"),
    ("People", "Alt+2"),
    ("Search", "Alt+3"),
    ("Toggle library sidebar", "F9"),
    ("Keyboard help", "F1"),
    ("Quit", "Ctrl+Q"),
)


def shortcut_text() -> str:
    """Describe the supported application, grid, and viewer keyboard shortcuts."""
    return "\n".join(f"{QKeySequence(key).toString()}: {label}" for label, key in SHORTCUTS) + (
        "\n\nPhoto grid: arrows to move, Enter to open, Ctrl/Shift to select.\n"
        "Viewer: Left/Right for previous/next; F11 toggles full screen; Escape exits full screen or returns to thumbnails.\n"
        "Wheel zooms; drag pans.\n"
        "Tab/Shift+Tab moves between controls; Space activates the focused button."
    )
