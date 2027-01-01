"""Verify opt-in Whisper setup with generated artifacts and no network downloads."""

import hashlib
import io
import platform
import tarfile
import threading
from pathlib import Path
from typing import Literal
from urllib.request import Request

import pytest
from PySide6.QtWidgets import QInputDialog, QWidget
from pytestqt.qtbot import QtBot

from focal.ai import whisper_setup
from focal.ai.embeddings import SemanticConfig, save_semantic_config
from focal.ai.models import FaceConfig, save_config
from focal.ai.whisper_setup import SetupArtifact, WhisperSetup, extract_setup_archive
from focal.core.media_tools import (
    WHISPER_LARGE_MODEL,
    WHISPER_MODEL,
    installed_whisper_model,
    media_executable,
    whisper_setup_root,
)
from focal.database.store import Store
from focal.ui.main_window import MainWindow
from focal.ui.settings_view import SettingsDialog


class DownloadResponse(io.BytesIO):
    """Serve a synthetic binary artifact with the same metadata as an HTTPS response."""

    def __init__(self, url: str, payload: bytes) -> None:
        """Record the response URL and declare the exact length of the provided payload."""
        super().__init__(payload)
        self.url = url
        self.headers = {"Content-Length": str(len(payload))}

    def geturl(self) -> str:
        """Return the final HTTPS URL after simulated transport."""
        return self.url


def tool_archive(filename: str, mode: str, files: dict[str, bytes]) -> bytes:
    """Build an upstream-shaped archive containing synthetic executable and notice files."""
    payload = io.BytesIO()
    folder = filename.split(".tar")[0]
    compression: Literal["w:gz", "w:xz"] = "w:gz" if mode == "gz" else "w:xz"
    with tarfile.open(fileobj=payload, mode=compression) as archive:
        for filename, data in files.items():
            entry = tarfile.TarInfo(f"{folder}/{filename}")
            entry.size = len(data)
            entry.mode = 0o755
            archive.addfile(entry, io.BytesIO(data))
    return payload.getvalue()


@pytest.fixture
def synthetic_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[WhisperSetup, dict[str, bytes], list[str]]:
    """Pin small local test archives and redirect setup storage into a private test directory."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("FLATPAK_ID", raising=False)
    release = "https://example.test/whisper/"
    command = b"#!/bin/sh\nexit 0\n"
    payloads = {
        release + "ggml-base.bin": b"generated model",
        release
        + "whisper-tools.tar.gz": tool_archive(
            "whisper-tools.tar.gz", "gz", {"whisper-cli": command, "LICENSE": b"MIT"}
        ),
        release
        + "ffmpeg-tools.tar.xz": tool_archive(
            "ffmpeg-tools.tar.xz",
            "xz",
            {
                "bin/ffmpeg": command,
                "bin/ffprobe": command,
                "bin/ffplay": command,
                "LICENSE.txt": b"LGPL",
            },
        ),
    }
    artifacts = [
        SetupArtifact(url, len(data), hashlib.sha256(data).hexdigest())
        for url, data in payloads.items()
    ]
    monkeypatch.setattr(whisper_setup, "MODEL", artifacts[0])
    monkeypatch.setattr(whisper_setup, "PACKAGES", {platform.machine(): tuple(artifacts[1:])})
    requests: list[str] = []

    def open_download(request: Request, timeout: float) -> DownloadResponse:
        """Serve an injected response and record each explicit request."""
        url = request.full_url
        requests.append(url)
        return DownloadResponse(url, payloads[url])

    return WhisperSetup(opener=open_download), payloads, requests


def test_setup_activates_verified_tools_and_reuses_them(
    synthetic_setup: tuple[WhisperSetup, dict[str, bytes], list[str]],
) -> None:
    """Publish all required files together and reuse a verified installation offline."""
    # Arrange
    setup, payloads, requests = synthetic_setup

    # Act
    model = setup.install(threading.Event(), lambda _: None)
    assert model is not None
    (model.parent / "active-model").unlink()
    legacy = installed_whisper_model()
    reused = setup.install(threading.Event(), lambda _: None)

    # Assert
    assert model == legacy == reused == installed_whisper_model()
    assert model.read_bytes() == payloads[next(iter(payloads))]
    assert requests == list(payloads)
    assert media_executable("whisper-cli") == str(model.parent / "whisper/whisper-cli")
    assert media_executable("ffprobe") == str(model.parent / "ffmpeg/bin/ffprobe")
    assert not (model.parent / "ffmpeg/bin/ffplay").exists()
    assert (model.parent / "whisper/LICENSE").read_text() == "MIT"
    assert (model.parent / "ffmpeg/LICENSE.txt").read_text() == "LGPL"


def test_setup_cancellation_and_checksum_failure_preserve_active_files(
    synthetic_setup: tuple[WhisperSetup, dict[str, bytes], list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Leave the active generation untouched when a replacement fails or is cancelled."""
    # Arrange
    setup, payloads, requests = synthetic_setup
    old_model = setup.install(threading.Event(), lambda _: None)
    assert old_model is not None
    previous = old_model.read_bytes()
    url = next(iter(payloads))
    updated = b"replacement model"
    monkeypatch.setattr(
        whisper_setup,
        "MODEL",
        SetupArtifact(url, len(updated), hashlib.sha256(updated).hexdigest()),
    )
    payloads[url] = b"x" * len(updated)

    # Act / Assert
    with pytest.raises(ValueError, match="checksum/size mismatch"):
        setup.install(threading.Event(), lambda _: None)

    # Arrange
    cancel = threading.Event()
    payloads[url] = updated

    def stop_after_download_starts(message: str) -> None:
        """Cancel once setup starts to download the replacement model."""
        if message.startswith("Downloading"):
            cancel.set()

    # Act
    result = setup.install(cancel, stop_after_download_starts)

    # Assert
    assert result is None
    assert installed_whisper_model() == old_model and old_model.read_bytes() == previous
    assert not list(setup.root.glob(".whisper-*"))


def test_archive_rejects_external_library_link(tmp_path: Path) -> None:
    """Reject a library symlink that could leave the staged directory."""
    # Arrange
    path = tmp_path / "whisper-tools.tar.gz"
    with tarfile.open(path, mode="w:gz") as archive:
        entry = tarfile.TarInfo("whisper-tools/libwhisper.so")
        entry.type = tarfile.SYMTYPE
        entry.linkname = "../../outside"
        archive.addfile(entry)

    # Act / Assert
    with pytest.raises(ValueError, match="Unsafe library link"):
        extract_setup_archive(path, tmp_path, "whisper", threading.Event())


def test_transcript_search_downloads_whisper_only_after_button_click(
    qtbot: QtBot,
    tmp_path: Path,
    synthetic_setup: tuple[WhisperSetup, dict[str, bytes], list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Allow explicit downloads before indexing, including from a Flatpak-hosted editor."""
    # Arrange
    setup, payloads, requests = synthetic_setup
    monkeypatch.setenv("FLATPAK_ID", "com.visualstudio.code")
    monkeypatch.setattr("focal.ui.transcripts.choose_whisper_preset", lambda _: WHISPER_MODEL)
    window = MainWindow(Store(tmp_path / "catalog"), tmp_path / "cache")
    qtbot.addWidget(window)
    window.show()

    # Act
    window.open_transcripts()
    dialog = window.transcript_dialog
    assert dialog is not None
    dialog.setup = setup

    # Assert
    assert dialog.setup_button.isEnabled() and not requests

    # Act
    dialog.setup_button.click()
    qtbot.waitUntil(lambda: dialog.setup_job is None and not dialog.jobs)

    # Assert
    assert requests == list(payloads)
    assert "Whisper setup is ready" in dialog.status.text()
    assert (whisper_setup_root() / "current").is_symlink()

    # Cleanup
    dialog.reject()
    qtbot.waitUntil(lambda: not window.busy())
    window.close()


def test_ai_models_table_configures_whisper(
    qtbot: QtBot,
    tmp_path: Path,
    synthetic_setup: tuple[WhisperSetup, dict[str, bytes], list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Show all model entry points and configure Whisper without opening a video."""
    # Arrange
    setup, payloads, requests = synthetic_setup
    base_requests = list(payloads)
    large_url = f"https://example.test/whisper/{WHISPER_LARGE_MODEL}"
    large = b"generated XL model"
    payloads[large_url] = large
    monkeypatch.setattr(
        whisper_setup,
        "LARGE_MODEL",
        SetupArtifact(large_url, len(large), hashlib.sha256(large).hexdigest()),
    )
    store = Store(tmp_path / "catalog")
    save_config(store, FaceConfig(detector="det.onnx", recognizer="rec.onnx", preset="buffalo_l"))
    save_semantic_config(
        store, SemanticConfig(architecture="ViT-B-16", checkpoint="model.safetensors")
    )
    answers = iter([None, 0, 1, 0])

    def answer(
        parent: QWidget,
        title: str,
        label: str,
        items: list[str],
        current: int,
        *,
        editable: bool,
    ) -> tuple[str, bool]:
        """Cancel once, then choose Base, XL, and Base again from fixed presets."""
        assert not editable and len(items) == 2
        assert "Base" in items[0] and "Large v3" in items[1]
        choice = next(answers)
        return ("", False) if choice is None else (items[choice], True)

    monkeypatch.setattr("focal.ui.settings_view.WhisperSetup", lambda: setup)
    monkeypatch.setattr(QInputDialog, "getItem", answer)
    dialog = SettingsDialog(store, tmp_path / "cache", lambda: False, lambda _: None)
    qtbot.addWidget(dialog)

    # Act
    dialog.show()
    tab = next(i for i in range(dialog.tabs.count()) if dialog.tabs.tabText(i) == "AI Models")
    dialog.tabs.setCurrentIndex(tab)
    qtbot.waitUntil(lambda: not dialog.jobs)
    dialog.whisper_download.click()
    feature_items = [dialog.models.item(row, 0) for row in range(dialog.models.rowCount())]
    whisper_item = dialog.models.item(2, 1)

    # Assert
    assert [item.text() for item in feature_items if item is not None] == [
        "Face recognition",
        "Search, tags, and Explore",
        "Video transcription",
        "Image captioning",
        "Text recognition (OCR)",
    ]
    assert dialog.face_settings.isVisible() and dialog.semantic_settings.isVisible()
    assert dialog.face_model_item.text() == "Buffalo L · Disabled"
    assert dialog.semantic_model_item.text() == "OpenCLIP ViT-B-16 · Disabled"
    assert whisper_item is not None and whisper_item.text() == "Not configured"
    assert not requests

    # Act
    dialog.whisper_download.click()
    qtbot.waitUntil(lambda: not dialog.jobs)

    # Assert
    assert requests == base_requests
    assert whisper_item.text() == "Whisper Base"

    # Act
    dialog.whisper_download.click()
    qtbot.waitUntil(lambda: not dialog.jobs)
    selected = installed_whisper_model()

    # Assert
    assert requests == [*base_requests, large_url]
    assert whisper_item.text() == "Whisper Large v3 · XL"
    assert selected is not None and selected.read_bytes() == large

    # Act
    dialog.whisper_download.click()
    qtbot.waitUntil(lambda: not dialog.jobs)
    selected = installed_whisper_model()

    # Assert
    assert requests == [*base_requests, large_url]
    assert whisper_item.text() == "Whisper Base"
    assert selected is not None and selected.name == WHISPER_MODEL

    # Cleanup
    dialog.reject()
