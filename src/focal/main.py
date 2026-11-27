"""Launch the desktop application, install integration, and isolate startup checks."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
import threading
from collections.abc import Callable
from importlib.resources import files
from pathlib import Path
from typing import BinaryIO

from PySide6.QtCore import QProcess, QThreadPool, QTimer
from PySide6.QtGui import QIcon, QImageReader
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox

from focal import __version__
from focal.core.catalog_lock import acquire_catalog_lock
from focal.core.desktop import APP_ID, install_desktop
from focal.core.jobs import Job
from focal.core.paths import xdg_path
from focal.core.settings import AppConfig, load_app_config
from focal.core.thumbnails import ensure_cache
from focal.database.store import Store
from focal.services.backup import apply_pending_restore
from focal.ui.main_window import MainWindow


def restart_arguments() -> list[str]:
    """Return interpreter arguments only for an unfrozen Python installation."""
    return [] if getattr(sys, "frozen", False) else ["-m", "focal.main"]


def restart_command() -> tuple[str, list[str]]:
    """Select the persistent AppImage or Python executable for safe relaunch."""
    if getattr(sys, "frozen", False) and os.environ.get("APPIMAGE"):
        return os.environ["APPIMAGE"], []
    return sys.executable, restart_arguments()


def main() -> int:
    """Parse command-line options and run the application or release utility."""
    parser = argparse.ArgumentParser(description="pidx — local, non-destructive photo manager")
    parser.add_argument("--version", action="version", version=f"pidx {__version__}")
    parser.add_argument(
        "--install-desktop",
        action="store_true",
        help="Install a launcher for this interpreter/application in your user desktop menu",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Check GUI startup using temporary storage, then exit",
    )
    args = parser.parse_args()
    if args.install_desktop:
        home = Path(os.environ.get("XDG_DATA_HOME", "")).expanduser()
        if not home.is_absolute():
            home = Path.home() / ".local/share"
        executable, arguments = restart_command()
        command = [executable, *arguments]
        for destination in install_desktop(home, command):
            print(destination)
        return 0
    temporary = tempfile.TemporaryDirectory(prefix="focal-smoke-") if args.smoke_test else None
    if temporary:
        for variable, directory in (
            ("XDG_DATA_HOME", "data"),
            ("XDG_CACHE_HOME", "cache"),
            ("XDG_CONFIG_HOME", "config"),
        ):
            os.environ[variable] = str(Path(temporary.name) / directory)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    app = QApplication(sys.argv)
    app.setApplicationName("pidx")
    app.setOrganizationName("focal")
    app.setApplicationVersion(__version__)
    app.setDesktopFileName(APP_ID)
    app.setWindowIcon(QIcon(str(files("focal").joinpath("resources/pidx.svg"))))
    app.setStyle("Fusion")
    QImageReader.setAllocationLimit(512)
    opening = QLabel("pidx · Opening your local library…")
    opening.setWindowTitle("pidx")
    opening.setMargin(40)
    opening.show()
    pool = QThreadPool()
    windows: list[MainWindow] = []
    stores: list[Store] = []
    locks: list[BinaryIO] = []
    smoke_failed = False

    def initialize(
        cancel: threading.Event, progress: Callable[[str], None]
    ) -> tuple[Store, Path, Path, AppConfig, BinaryIO]:
        """Open private storage and prepare the catalog before creating the main window."""
        data = xdg_path("XDG_DATA_HOME", ".local/share")
        lock = acquire_catalog_lock(data)
        try:
            apply_pending_restore(data)
            store = Store(data / "library.sqlite")
            config = load_app_config(store)
            config.validate()
            default_cache = xdg_path("XDG_CACHE_HOME", ".cache") / "thumbnails"
            cache = (
                Path(config.cache_path).expanduser().resolve()
                if config.cache_path
                else default_cache
            )
            ensure_cache(cache, adopt_legacy=not config.cache_path)
            return store, cache, default_cache, config, lock
        except Exception:
            lock.close()
            raise

    def ready(result: tuple[Store, Path, Path, AppConfig, BinaryIO]) -> None:
        """Apply a completed worker result only to the current view generation."""
        store, cache, default_cache, config, lock = result
        stores.append(store)
        locks.append(lock)
        window = MainWindow(store, cache, config, default_cache)
        windows.append(window)
        window.show()
        opening.close()
        if args.smoke_test:

            def finish_smoke() -> None:
                """Close the isolated startup check after all initialization work settles."""
                if window.closing:
                    return
                if window.busy():
                    QTimer.singleShot(50, finish_smoke)
                else:
                    print(f"pidx {__version__}: isolated startup OK", flush=True)
                    window.close()

            QTimer.singleShot(50, finish_smoke)

    def failed(message: str) -> None:
        """Display the worker failure while retaining existing catalog data."""
        if not args.smoke_test:
            QMessageBox.critical(opening, "Could not open the library", message)
        else:
            logging.error("Startup smoke failed: %s", message)
        app.exit(1)

    job = Job(initialize)
    job.signals.result.connect(ready)
    job.signals.error.connect(failed)
    pool.start(job)

    def smoke_timeout() -> None:
        """Fail a stalled startup check and initiate safe worker shutdown."""
        nonlocal smoke_failed
        smoke_failed = True
        if windows:
            for window in windows:
                window.close()
        else:
            app.exit(1)

    if args.smoke_test:
        QTimer.singleShot(20000, smoke_timeout)
    result = app.exec()
    if smoke_failed:
        result = 1
    pool.waitForDone()
    for store in stores:
        store.engine.dispose()
    for lock in locks:
        lock.close()
    if app.property("restartRequested"):
        executable, arguments = restart_command()
        started, _ = QProcess.startDetached(executable, arguments)
        if not started:
            logging.error("Restore is staged. Open pidx again to finish restoration.")
    if temporary:
        temporary.cleanup()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
