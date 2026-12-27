"""Debounced directory events with bounded watches and periodic reconciliation."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from pathlib import Path

from PySide6 import QtCore
from PySide6.QtCore import QFileSystemWatcher, QObject, QThreadPool, QTimer, Signal

from focal.core.jobs import Job
from focal.core.settings import AppConfig


class LibraryMonitor(QObject):
    """Debounce bounded filesystem watches and reconcile missed directory changes."""

    changed = Signal(str)

    def __init__(self, pool: QThreadPool, parent: QtCore.QObject | None = None) -> None:
        """Create debounced filesystem watches and a periodic reconciliation timer."""
        super().__init__(parent)
        self.pool = pool
        self.jobs: set[Job] = set()
        self.roots: list[str] = []
        self.excluded: list[Path] = []
        self.config = AppConfig(monitoring=False)
        self.stopped = False
        self.generation = 0
        self.watcher = QFileSystemWatcher(self)
        self.watcher.directoryChanged.connect(self.directory_changed)
        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.timeout.connect(self.flush)
        self.periodic = QTimer(self)
        self.periodic.timeout.connect(self.reconcile)
        self.pending: set[str] = set()

    def configure(self, roots: list[str], config: AppConfig, excluded: list[Path]) -> None:
        """Configure the connection or watcher before starting catalog work."""
        self.stopped = False
        self.roots, self.config, self.excluded = roots, config, excluded
        self.generation += 1
        generation = self.generation
        self.periodic.stop()
        self.debounce.stop()
        self.pending.clear()
        if self.watcher.directories():
            self.watcher.removePaths(self.watcher.directories())
        if not config.monitoring or not roots:
            return
        self.debounce.setInterval(config.debounce_ms)
        self.periodic.start(config.reconcile_seconds * 1000)

        def discover(cancel: threading.Event, progress: Callable[[str], None]) -> list[str]:
            """Collect a bounded directory-watch set while excluding managed storage."""
            directories = set()
            for name in roots:
                root = Path(name)
                root_exclusions = [item for item in excluded if not root.is_relative_to(item)]
                if root.parent.is_dir():
                    directories.add(str(root.parent))
                for directory, children, _ in os.walk(root, followlinks=False):
                    if cancel.is_set() or len(directories) >= 2048:
                        break
                    children[:] = [
                        child
                        for child in children
                        if not Path(directory, child).is_symlink()
                        and not any(
                            Path(directory, child).is_relative_to(exclude)
                            for exclude in root_exclusions
                        )
                    ]
                    directories.add(directory)
            return sorted(directories)[:2048]

        job = Job(discover)

        def ready(directories: list[str]) -> None:
            """Apply a completed worker result only to the current view generation."""
            if directories and not self.stopped and generation == self.generation:
                self.watcher.addPaths(directories)

        job.signals.result.connect(ready)
        job.signals.finished.connect(lambda: self.jobs.discard(job))
        self.jobs.add(job)
        self.pool.start(job)

    def directory_changed(self, directory: str) -> None:
        """Debounce relevant directory events while excluding managed storage subtrees."""
        if self.stopped or not self.config.monitoring:
            return
        path = Path(directory)
        for root in self.roots:
            folder = Path(root)
            if path == folder.parent or path.is_relative_to(folder):
                if not any(
                    path.is_relative_to(excluded) and not folder.is_relative_to(excluded)
                    for excluded in self.excluded
                ):
                    self.pending.add(root)
        if self.pending:
            self.debounce.start()

    def flush(self) -> None:
        """Write the bounded vector batch before continuing generation construction."""
        if not self.stopped:
            for root in sorted(self.pending):
                self.changed.emit(root)
        self.pending.clear()

    def reconcile(self) -> None:
        """Request periodic rescans to cover missed events and unavailable directory watches."""
        if not self.stopped and self.config.monitoring:
            for root in self.roots:
                self.changed.emit(root)

    def stop(self) -> None:
        """Report synthetic progress and request a resumable shutdown interruption."""
        self.stopped = True
        self.generation += 1
        self.periodic.stop()
        self.debounce.stop()
        self.pending.clear()
        if self.watcher.directories():
            self.watcher.removePaths(self.watcher.directories())
        for job in self.jobs:
            job.cancel.set()
