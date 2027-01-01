"""Verify semantic settings behavior with synthetic local fixtures."""

from __future__ import annotations

import hashlib
import threading
from concurrent.futures import CancelledError
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from pytestqt.qtbot import QtBot
from test_model_catalog import Response

from focal.ai.embeddings import SemanticConfig
from focal.ai.model_catalog import CLIP_CHECKPOINT, CLIP_CHECKPOINTS, CheckpointManager
from focal.ui.semantic_settings import SemanticSettings


@pytest.fixture
def checkpoint_manager(tmp_path: Path) -> tuple[CheckpointManager, list[bool]]:
    """Provide an injected checkpoint downloader and recorded network attempts."""
    data = b"generated-test-checkpoint"
    artifact = replace(CLIP_CHECKPOINT, size=len(data), sha256=hashlib.sha256(data).hexdigest())
    calls = []

    def opener(*args: Any, **kwargs: Any) -> Response:
        """Return a synthetic archive response and record the explicit request."""
        calls.append(True)
        return Response(data)

    return CheckpointManager(tmp_path / "models", artifact, opener), calls


def test_explicit_checkpoint_download_and_offline_reuse(
    checkpoint_manager: tuple[CheckpointManager, list[bool]],
) -> None:
    """Verify explicit checkpoint download and offline reuse."""

    # Arrange
    manager, calls = checkpoint_manager

    # Act
    cancel = threading.Event()

    # Assert
    assert manager.inspect(cancel) is None

    # Act / Assert
    with pytest.raises(ValueError, match="license"):
        manager.install(cancel, lambda _: None)
    assert not calls

    # Act
    path = manager.install(cancel, lambda _: None, license_accepted=True)

    # Assert
    assert path.read_bytes() == b"generated-test-checkpoint"

    # Act
    install_result = manager.install(cancel, lambda _: None, license_accepted=True)

    # Assert
    assert install_result == path
    assert len(calls) == 1

    # Act
    path.write_bytes(b"broken")

    # Assert
    assert manager.inspect(cancel) is None

    # Act
    manager.install(cancel, lambda _: None, license_accepted=True)

    # Assert
    assert len(calls) == 2


def test_checkpoint_download_cancellation_cleans_staging(
    checkpoint_manager: tuple[CheckpointManager, list[bool]],
) -> None:
    """Verify checkpoint download cancellation cleans staging."""

    # Arrange
    manager, _ = checkpoint_manager
    cancel = threading.Event()

    class CancelResponse(Response):
        """Represent cancel response state and behavior."""

        def read(self, size: int | None = -1) -> bytes:
            """Load the requested records or image data outside the GUI thread."""
            cancel.set()
            return super().read(size)

    # Act
    manager.opener = lambda *args, **kwargs: CancelResponse(b"generated-test-checkpoint")

    # Act / Assert
    with pytest.raises(CancelledError):
        manager.install(cancel, lambda _: None, license_accepted=True)
    assert not manager.path.exists()
    assert not [path for path in manager.root.glob(".clip-*") if path.is_dir()]


def test_semantic_settings_download_config_and_vocabulary(
    qtbot: QtBot, checkpoint_manager: tuple[CheckpointManager, list[bool]]
) -> None:
    """Verify semantic settings download config and vocabulary."""

    # Arrange
    manager, calls = checkpoint_manager
    dialog = SemanticSettings(SemanticConfig(), (manager,))
    qtbot.addWidget(dialog)
    dialog.show()

    # Act
    qtbot.waitUntil(lambda: not dialog.jobs)

    # Assert
    assert not calls
    assert not dialog.download_button.isEnabled()

    # Arrange
    dialog.ack.setChecked(True)

    # Act
    dialog.download()
    qtbot.waitUntil(lambda: not dialog.jobs and bool(dialog.checkpoint.text()))

    # Assert
    assert dialog.enabled.isChecked()

    # Arrange
    dialog.vocabulary.setPlainText("Beach, Dog\nSunset")
    dialog.threshold.setValue(0.4)

    # Act
    dialog.accept()

    # Assert
    assert dialog.config.checkpoint == str(manager.path)
    assert dialog.config.vocabulary == ("Beach", "Dog", "Sunset")
    assert dialog.config.tag_threshold == 0.4

    # Arrange
    reopened = SemanticSettings(dialog.config, (manager,))
    qtbot.addWidget(reopened)

    # Act
    qtbot.waitUntil(lambda: not reopened.jobs)

    # Assert
    assert len(calls) == 1
    assert reopened.checkpoint.text() == str(manager.path)

    # Cleanup
    reopened.reject()


def test_presets_keep_separate_licenses_and_installations(
    qtbot: QtBot, checkpoint_manager: tuple[CheckpointManager, list[bool]]
) -> None:
    """Select and install an alternate preset while keeping the legacy model identifiable."""
    # Arrange
    legacy, calls = checkpoint_manager
    managers = tuple(
        CheckpointManager(
            legacy.root,
            replace(artifact, size=legacy.artifact.size, sha256=legacy.artifact.sha256),
            legacy.opener,
        )
        for artifact in CLIP_CHECKPOINTS
    )
    dialog = SemanticSettings(SemanticConfig(), managers)
    qtbot.addWidget(dialog)

    # Act
    qtbot.waitUntil(lambda: not dialog.jobs)
    default_model = dialog.selected_manager()
    dialog.ack.setChecked(True)
    dialog.choice.setCurrentIndex(len(managers) - 1)
    qtbot.waitUntil(lambda: not dialog.jobs)

    # Assert
    assert default_model is managers[0]
    assert dialog.choice.count() == len(managers) + 1
    assert dialog.architecture.currentText() == "ViT-H-14"
    assert managers[-1].artifact.license_url in dialog.license_link.text()
    assert not dialog.ack.isChecked()
    assert not calls

    # Act
    dialog.ack.setChecked(True)
    dialog.download_button.click()
    qtbot.waitUntil(lambda: not dialog.jobs)
    dialog.accept()

    # Assert
    assert len(calls) == 1
    assert dialog.config.checkpoint == str(managers[-1].path)
    assert managers[-1].path.is_file()
    assert all(not manager.path.exists() for manager in managers[:-1])

    # Arrange
    config = replace(SemanticConfig(), checkpoint=str(legacy.path), license_accepted=True)
    legacy_dialog = SemanticSettings(config, managers)
    qtbot.addWidget(legacy_dialog)

    # Act
    qtbot.waitUntil(lambda: not legacy_dialog.jobs)
    selected_model = legacy_dialog.selected_manager()
    legacy_dialog.choice.setCurrentIndex(len(managers))

    # Assert
    assert selected_model is managers[1]
    assert legacy_dialog.selected_manager() is None
    assert not legacy_dialog.checkpoint.isReadOnly()
    assert not legacy_dialog.ack.isChecked()
    assert len(calls) == 1

    # Cleanup
    legacy_dialog.reject()
