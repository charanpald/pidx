"""Verify model catalog behavior with synthetic local fixtures."""

from __future__ import annotations

import hashlib
import io
import threading
import urllib.request
import zipfile
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

import pytest

from focal.ai.model_catalog import CATALOG, DownloadProgress, ModelManager, ModelPreset


class Response(io.BytesIO):
    """Provide an in-memory HTTPS response for synthetic archive download tests."""

    def __init__(self, data: bytes) -> None:
        """Wrap synthetic archive bytes and expose deterministic HTTP download headers."""
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))}

    def geturl(self) -> str:
        """Identify the synthetic HTTPS archive response used by the downloader."""
        return "https://release-assets.githubusercontent.com/synthetic-model.zip"


@pytest.fixture
def archive_factory(monkeypatch: pytest.MonkeyPatch) -> Callable[..., tuple[ModelPreset, bytes]]:
    """Provide a factory for valid or deliberately malformed synthetic model archives."""

    def make(
        extra: list[tuple[str, bytes]] | None = None,
        detector: bytes = b"synthetic-detector",
        recognizer: bytes = b"synthetic-recognizer",
    ) -> tuple[ModelPreset, bytes]:
        """Build a synthetic model archive and its matching pinned test preset."""
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("nested/det_10g.onnx", detector)
            archive.writestr("nested/w600k_r50.onnx", recognizer)
            archive.writestr("unused-demographic-model.onnx", b"not installed")
            for name, value in extra or []:
                archive.writestr(name, value)
        data = stream.getvalue()
        preset = replace(
            CATALOG["buffalo_l"], archive_size=len(data), sha256=hashlib.sha256(data).hexdigest()
        )
        monkeypatch.setitem(CATALOG, preset.id, preset)
        return preset, data

    return make


def test_explicit_install_verified_and_reused_offline(
    tmp_path: Path, archive_factory: Callable[..., tuple[ModelPreset, bytes]]
) -> None:
    """Verify explicit install verified and reused offline."""

    # Arrange
    preset, data = archive_factory()
    calls = []

    def opener(request: urllib.request.Request, timeout: int) -> Response:
        """Return a synthetic archive response and record the explicit request."""
        calls.append(request.full_url)
        assert timeout == 15
        return Response(data)

    manager = ModelManager(tmp_path / "models", opener)

    # Act
    cancel = threading.Event()

    # Assert
    assert manager.inspect(preset.id, cancel) is None
    assert not calls

    # Act / Assert
    with pytest.raises(ValueError, match="license"):
        manager.install(preset.id, cancel)
    assert not calls

    # Arrange
    events: list[DownloadProgress] = []

    # Act
    result = manager.install(preset.id, cancel, events.append, license_accepted=True)

    # Assert
    assert result.detector.read_bytes() == b"synthetic-detector"
    assert result.recognizer.read_bytes() == b"synthetic-recognizer"
    assert not (result.detector.parent / "unused-demographic-model.onnx").exists()
    assert (result.detector.parent / "LICENSE.txt").exists()
    assert result.detector.stat().st_mode & 0o077 == 0
    assert manager.inspect(preset.id, cancel) == result

    # Act
    install_result = manager.install(preset.id, cancel, license_accepted=True)

    # Assert
    assert install_result == result
    assert calls == [preset.url]
    assert events[-1].stage == "Installed"

    # Act
    result.detector.write_bytes(b"corrupt")

    # Assert
    assert manager.inspect(preset.id, cancel) is None

    # Act
    manager.install(preset.id, cancel, license_accepted=True)

    # Assert
    assert len(calls) == 2
    assert result.detector.read_bytes() == b"synthetic-detector"


def test_bad_checksum_does_not_replace_existing_install(
    tmp_path: Path, archive_factory: Callable[..., tuple[ModelPreset, bytes]]
) -> None:
    """Verify bad checksum does not replace existing install."""

    # Arrange
    preset, first = archive_factory()
    manager = ModelManager(tmp_path, lambda *args, **kwargs: Response(first))

    # Act
    result = manager.install(preset.id, threading.Event(), license_accepted=True)
    old_manifest = (result.detector.parent / "installation.json").read_bytes()
    newer, data = archive_factory(detector=b"new-detector")
    manager.opener = lambda *args, **kwargs: Response(data[:-1] + b"x")

    # Act / Assert
    with pytest.raises(ValueError, match="checksum"):
        manager.install(newer.id, threading.Event(), license_accepted=True)
    assert result.detector.read_bytes() == b"synthetic-detector"
    assert (result.detector.parent / "installation.json").read_bytes() == old_manifest
    assert not list(tmp_path.glob(".buffalo_l-*"))


def test_cancellation_cleans_staging_and_allows_retry(
    tmp_path: Path, archive_factory: Callable[..., tuple[ModelPreset, bytes]]
) -> None:
    """Verify cancellation cleans staging and allows retry."""

    # Arrange
    preset, data = archive_factory()
    cancel = threading.Event()

    class Cancelling(Response):
        """Represent cancelling state and behavior."""

        def read(self, size: int | None = -1) -> bytes:
            """Load the requested records or image data outside the GUI thread."""
            value = super().read(size)
            cancel.set()
            return value

    # Act
    manager = ModelManager(tmp_path, lambda *args, **kwargs: Cancelling(data))

    # Act / Assert
    with pytest.raises(CancelledError):
        manager.install(preset.id, cancel, license_accepted=True)
    assert not (tmp_path / preset.id).exists()
    assert not list(tmp_path.glob(".buffalo_l-*"))

    # Arrange
    cancel.clear()
    manager.opener = lambda *args, **kwargs: Response(data)

    # Act
    install_result = manager.install(preset.id, cancel, license_accepted=True)

    # Assert
    assert install_result


@pytest.mark.parametrize(
    "name", ["../det_10g.onnx", "/outside.onnx", "unsafe\\model.onnx", "duplicate/det_10g.onnx"]
)
def test_reject_unsafe_or_duplicate_archive_members(
    tmp_path: Path, archive_factory: Callable[..., tuple[ModelPreset, bytes]], name: str
) -> None:
    """Verify reject unsafe or duplicate archive members."""

    # Arrange
    preset, data = archive_factory(extra=[(name, b"malicious")])

    # Act
    manager = ModelManager(tmp_path, lambda *args, **kwargs: Response(data))

    # Act / Assert
    with pytest.raises(ValueError, match="Unsafe|Expected one"):
        manager.install(preset.id, threading.Event(), license_accepted=True)
    assert not (tmp_path / preset.id).exists()


def test_reject_symlinks_and_missing_models(
    tmp_path: Path, archive_factory: Callable[..., tuple[ModelPreset, bytes]]
) -> None:
    """Verify reject symlinks and missing models."""

    # Arrange
    symlink = zipfile.ZipInfo("linked.onnx")
    symlink.create_system = 3
    symlink.external_attr = 0o120777 << 16
    preset, data = archive_factory(extra=[(symlink, b"../outside")])

    # Act
    manager = ModelManager(tmp_path, lambda *args, **kwargs: Response(data))

    # Act / Assert
    with pytest.raises(ValueError, match="Unsafe"):
        manager.install(preset.id, threading.Event(), license_accepted=True)
    assert not (tmp_path / preset.id).exists()


def test_network_errors_and_wrong_sizes_leave_no_install(
    tmp_path: Path, archive_factory: Callable[..., tuple[ModelPreset, bytes]]
) -> None:
    """Verify network errors and wrong sizes leave no install."""

    # Arrange
    preset, data = archive_factory()

    def offline(*args: Any, **kwargs: Any) -> NoReturn:
        """Simulate an unavailable network without making an external connection."""
        raise OSError("offline")

    # Act
    manager = ModelManager(tmp_path, offline)

    # Act / Assert
    with pytest.raises(OSError, match="offline"):
        manager.install(preset.id, threading.Event(), license_accepted=True)

    # Act
    manager.opener = lambda *args, **kwargs: Response(b"html error page")

    # Act / Assert
    with pytest.raises(ValueError, match="size"):
        manager.install(preset.id, threading.Event(), license_accepted=True)
    assert not list(tmp_path.glob(".buffalo_l-*"))
    assert not (tmp_path / preset.id).exists()
