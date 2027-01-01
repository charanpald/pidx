"""Verify model picker behavior with synthetic local fixtures."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any, NoReturn
from urllib.request import Request

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QDialog, QMessageBox
from pytestqt.qtbot import QtBot
from test_model_catalog import Response
from test_model_catalog import archive_factory as archive_factory

from focal.ai.model_catalog import ADAFACE_PRESET_ID, CATALOG, ModelManager, ModelPreset
from focal.ai.models import FaceConfig, load_config, save_config
from focal.database.store import Store
from focal.ui.face_settings import FaceSettings


def test_picker_download_save_and_offline_reuse(
    qtbot: QtBot, tmp_path: Path, archive_factory: Callable[..., tuple[ModelPreset, bytes]]
) -> None:
    """Verify picker download save and offline reuse."""

    # Arrange
    preset, data = archive_factory()
    calls = []
    main_thread = threading.get_ident()

    def opener(*args: Any, **kwargs: Any) -> Response:
        """Return a synthetic archive response and record the explicit request."""
        assert threading.get_ident() != main_thread
        calls.append(True)
        return Response(data)

    manager = ModelManager(tmp_path / "models", opener)
    dialog = FaceSettings(FaceConfig(), manager=manager)
    qtbot.addWidget(dialog)
    dialog.show()

    # Act
    qtbot.waitUntil(lambda: not dialog.jobs)

    # Assert
    assert dialog.selector.count() == 5
    assert dialog.selector.currentData() == "buffalo_l"
    assert not calls
    assert not dialog.download_button.isEnabled()

    # Act
    dialog.download()

    # Assert
    assert not calls

    # Act
    dialog.license_ack.setChecked(True)
    dialog.download_button.click()
    qtbot.waitUntil(lambda: not dialog.jobs and dialog.ready is not None)

    # Assert
    assert dialog.enabled.isChecked()
    assert dialog.detector.text().endswith(preset.detector)
    assert calls == [True]

    # Act
    dialog.accept()

    # Assert
    assert dialog.result() == QDialog.DialogCode.Accepted

    # Arrange
    store = Store(tmp_path / "db")
    save_config(store, dialog.config)

    # Act
    observed_load_config_1 = load_config(store)

    # Assert
    assert observed_load_config_1.preset == preset.id

    # Act
    reopened = FaceSettings(load_config(store), manager=manager)
    qtbot.addWidget(reopened)
    qtbot.waitUntil(lambda: not reopened.jobs)

    # Assert
    assert reopened.ready is not None
    assert reopened.license_ack.isChecked()
    assert "offline" in reopened.status.text()
    assert calls == [True]
    # Changing the selected weights requires fresh acknowledgement.
    # Act
    reopened.selector.setCurrentIndex(1)
    qtbot.waitUntil(lambda: not reopened.jobs)

    # Assert
    assert reopened.ready is None
    assert not reopened.license_ack.isChecked()
    assert not reopened.detector.text()

    # Cleanup
    reopened.reject()


def test_adaface_picker_installs_pinned_onnx_files(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Require AdaFace consent and verify both downloaded files before offline reuse."""
    # Arrange
    preset = CATALOG[ADAFACE_PRESET_ID]
    payloads = {file.url: file.filename.encode() for file in preset.files}
    files = tuple(
        replace(file, size=len(payloads[file.url]), sha256=sha256(payloads[file.url]).hexdigest())
        for file in preset.files
    )
    monkeypatch.setitem(CATALOG, preset.id, replace(preset, files=files))
    requests: list[str] = []

    def opener(request: Request, timeout: float) -> Response:
        """Supply synthetic data at each pinned URL and count explicit requests."""
        requests.append(request.full_url)
        return Response(payloads[request.full_url])

    manager = ModelManager(tmp_path / "models", opener)
    dialog = FaceSettings(FaceConfig(), manager=manager)
    qtbot.addWidget(dialog)

    # Act
    dialog.selector.setCurrentIndex(dialog.selector.findData(preset.id))
    qtbot.waitUntil(lambda: not dialog.jobs)
    dialog.download()

    # Assert
    assert "Michigan State University" in dialog.license_label.text()
    assert not requests

    # Act
    dialog.license_ack.setChecked(True)
    dialog.download_button.click()
    qtbot.waitUntil(lambda: not dialog.jobs and dialog.ready is not None)
    dialog.accept()
    installed = manager.inspect(preset.id, threading.Event())

    # Assert
    assert installed is not None
    assert requests == list(payloads)
    assert installed.detector.read_bytes() == payloads[files[0].url]
    assert installed.recognizer.read_bytes() == payloads[files[1].url]
    assert dialog.config.preset == preset.id
    assert dialog.config.recognizer == str(installed.recognizer)

    # Act
    installed.recognizer.write_bytes(b"invalid recognizer")
    damaged = manager.inspect(preset.id, threading.Event())

    # Assert
    assert damaged is None
    assert requests == list(payloads)


def test_custom_files_remain_available(qtbot: QtBot, tmp_path: Path) -> None:
    """Verify custom files remain available."""

    # Arrange
    config = FaceConfig(
        detector=str(tmp_path / "own-det.onnx"),
        recognizer=str(tmp_path / "own-rec.onnx"),
        license_note="My licensed models",
        license_accepted=True,
    )
    dialog = FaceSettings(config, manager=ModelManager(tmp_path / "models"))

    # Act
    qtbot.addWidget(dialog)

    # Assert
    assert dialog.selector.currentData() == "custom"
    assert not dialog.jobs

    # Arrange
    dialog.selector.setCurrentIndex(0)
    qtbot.waitUntil(lambda: not dialog.jobs)

    # Act
    dialog.selector.setCurrentIndex(dialog.selector.findData("custom"))

    # Assert
    assert dialog.detector.text() == config.detector
    assert dialog.recognizer.text() == config.recognizer
    assert not dialog.license_ack.isChecked()

    # Cleanup
    dialog.reject()


def test_closing_cancels_download_without_blocking_gui(
    qtbot: QtBot, tmp_path: Path, archive_factory: Callable[..., tuple[ModelPreset, bytes]]
) -> None:
    """Verify closing cancels download without blocking gui."""

    # Arrange
    preset, data = archive_factory()
    started, release = threading.Event(), threading.Event()

    class SlowResponse(Response):
        """Represent slow response state and behavior."""

        def read(self, size: int | None = -1) -> bytes:
            """Load the requested records or image data outside the GUI thread."""
            started.set()
            release.wait(timeout=3)
            return super().read(size)

    manager = ModelManager(tmp_path / "models", lambda *args, **kwargs: SlowResponse(data))
    dialog = FaceSettings(FaceConfig(), manager=manager)
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitUntil(lambda: not dialog.jobs)
    dialog.license_ack.setChecked(True)
    beats = []
    timer = QTimer()
    timer.timeout.connect(lambda: beats.append(True))

    # Act
    timer.start(1)

    # Assert
    try:
        dialog.download()
        qtbot.waitUntil(started.is_set)
        qtbot.waitUntil(lambda: len(beats) > 2)
        dialog.reject()
        assert dialog.closing
        assert dialog.isVisible()
        release.set()
        qtbot.waitUntil(lambda: not dialog.jobs and not dialog.isVisible())
        assert not (manager.root / preset.id).exists()
        assert not list(manager.root.glob(".buffalo_l-*"))
    finally:
        release.set()
        timer.stop()


def test_download_failure_is_recoverable(
    qtbot: QtBot,
    tmp_path: Path,
    archive_factory: Callable[..., tuple[ModelPreset, bytes]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify download failure is recoverable."""

    # Arrange
    archive_factory()
    errors = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: errors.append(args[-1]))

    def offline(*args: Any, **kwargs: Any) -> NoReturn:
        """Simulate an unavailable network without making an external connection."""
        raise OSError("network is unavailable")

    dialog = FaceSettings(FaceConfig(), manager=ModelManager(tmp_path / "models", offline))
    qtbot.addWidget(dialog)
    qtbot.waitUntil(lambda: not dialog.jobs)
    dialog.license_ack.setChecked(True)

    # Act
    dialog.download()
    qtbot.waitUntil(lambda: not dialog.jobs)

    # Assert
    assert errors and "network is unavailable" in errors[0]
    assert dialog.ready is None
    assert dialog.download_button.isEnabled()
    assert "failed" in dialog.status.text()

    # Cleanup
    dialog.reject()
