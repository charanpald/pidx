"""Run cancellable local work in Qt thread pools and marshal outcomes through signals."""

from __future__ import annotations

import logging
import threading
import traceback
from collections.abc import Callable

from PySide6.QtCore import QObject, QRunnable, Signal, Slot


class CancellationToken(threading.Event):
    """Signal cancellation and distinguish shutdown recovery from explicit cancellation."""

    def __init__(self) -> None:
        """Start with cancellation clear and automatic restart recovery disabled."""
        super().__init__()
        self.resume_on_restart = False


class Signals(QObject):
    """Deliver worker progress, results, failures, and completion to Qt receivers."""

    progress = Signal(str)
    detail = Signal(object)
    indexing = Signal(str, int, int)
    result = Signal(object)
    error = Signal(str)
    finished = Signal()


class Job(QRunnable):
    """Run a cancellable operation in a Qt worker and report its outcome."""

    def __init__(
        self, function: Callable[[CancellationToken, Callable[[str], None]], object]
    ) -> None:
        """Bind the typed worker operation to its cancellation token and Qt result signals."""
        super().__init__()
        self.function = function
        self.signals = Signals()
        self.cancel = CancellationToken()

    @Slot()
    def run(self) -> None:
        """Execute the operation and retain its progress and final outcome."""
        try:
            if self.cancel.is_set():
                return
            self.signals.result.emit(self.function(self.cancel, self.signals.progress.emit))
        except Exception:
            logging.getLogger(__name__).exception("Background operation failed")
            self.signals.error.emit(traceback.format_exc())
        finally:
            self.signals.finished.emit()
