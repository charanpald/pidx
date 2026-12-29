"""Hand a local photo to another desktop application on explicit request."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Literal, cast
from uuid import uuid4

from PySide6.QtCore import SLOT, QObject, QProcess, QUrl, Slot
from PySide6.QtDBus import (
    QDBusConnection,
    QDBusMessage,
    QDBusPendingCallWatcher,
    QDBusUnixFileDescriptor,
)
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFileDialog, QMessageBox, QWidget

PORTAL_SERVICE = "org.freedesktop.portal.Desktop"
PORTAL_PATH = "/org/freedesktop/portal/desktop"


class PortalFileRequest(QObject):
    """Hold an asynchronous desktop request until it succeeds, is cancelled, or fails."""

    def __init__(
        self,
        parent: QWidget,
        path: Path,
        method: Literal["OpenFile", "OpenDirectory"],
        options: dict[str, bool],
        fallback: Callable[[], None],
    ) -> None:
        """Send a read-only file descriptor and use the fallback if the portal fails."""
        super().__init__(parent)
        self.fallback: Callable[[], None] | None = fallback
        bus = QDBusConnection.sessionBus()
        if not bus.isConnected():
            self.complete(use_fallback=True)
            return
        try:
            with path.open("rb") as photo_file:
                descriptor = QDBusUnixFileDescriptor(photo_file.fileno())
        except OSError:
            self.complete(use_fallback=True)
            return

        token = "pidx_" + uuid4().hex
        sender = bus.baseService().removeprefix(":").replace(".", "_")
        request_path = f"{PORTAL_PATH}/request/{sender}/{token}"
        # PySide's runtime takes the str returned by SLOT, although its stub declares bytes.
        subscribe = cast(Callable[[str, str, str, str, QObject, str], bool], bus.connect)
        # The portal can emit Response before the method reply reaches the client.
        if not subscribe(
            PORTAL_SERVICE,
            request_path,
            "org.freedesktop.portal.Request",
            "Response",
            self,
            SLOT("response(uint,QVariantMap)"),
        ):
            self.complete(use_fallback=True)
            return
        message = QDBusMessage.createMethodCall(
            PORTAL_SERVICE, PORTAL_PATH, "org.freedesktop.portal.OpenURI", method
        )
        message.setArguments(["", descriptor, {**options, "handle_token": token}])
        watcher = QDBusPendingCallWatcher(bus.asyncCall(message, 5000), self)
        watcher.finished.connect(self.accepted)

    def accepted(self, watcher: QDBusPendingCallWatcher) -> None:
        """Recover from a portal method error while leaving accepted requests to respond."""
        if watcher.isError():
            self.complete(use_fallback=True)
        watcher.deleteLater()

    @Slot("uint", "QVariantMap")
    def response(self, code: int, results: dict[str, object]) -> None:
        """Leave cancellation terminal and fall back on a portal request failure."""
        self.complete(use_fallback=code == 2)

    def complete(self, *, use_fallback: bool) -> None:
        """Finish once, even if both a method reply and response report a failure."""
        fallback, self.fallback = self.fallback, None
        self.deleteLater()
        if use_fallback and fallback is not None:
            fallback()


def open_in_editor(parent: QWidget, path: Path) -> None:
    """Ask the desktop to choose an editor, with a local executable picker as fallback."""

    def choose_executable() -> None:
        """Launch the selected executable with the original photo path as one argument."""
        if not path.is_file():
            QMessageBox.warning(parent, "Photo unavailable", "The original file is unavailable.")
            return
        executable, _ = QFileDialog.getOpenFileName(parent, "Choose an image editor executable")
        if executable:
            started, _ = QProcess.startDetached(executable, [str(path)])
            if not started:
                QMessageBox.warning(parent, "Editor could not be opened", executable)

    PortalFileRequest(parent, path, "OpenFile", {"ask": True}, choose_executable)


def reveal_in_file_manager(parent: QWidget, path: Path) -> None:
    """Reveal a photo when supported and open its containing folder otherwise."""

    def open_folder() -> None:
        """Open the folder using the desktop's default file manager."""
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent))):
            QMessageBox.warning(parent, "File manager could not be opened", str(path.parent))

    PortalFileRequest(parent, path, "OpenDirectory", {}, open_folder)
