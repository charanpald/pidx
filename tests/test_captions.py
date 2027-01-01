"""Exercise on-demand image captions with synthetic files and a tiny offline BLIP model."""

from __future__ import annotations

import hashlib
import socket
import threading
from dataclasses import replace
from pathlib import Path
from typing import NoReturn
from urllib.request import Request

import pytest
from PIL import Image
from PySide6.QtWidgets import QMessageBox, QWidget
from pytestqt.qtbot import QtBot
from test_core import dataset
from test_model_catalog import Response

from focal.ai.captioning import generate_blip_caption
from focal.ai.model_catalog import BLIP_CAPTION, CheckpointManager
from focal.core.scanner import scan
from focal.core.search import SearchFilters
from focal.database.store import Photo, Store
from focal.services.captions import Caption, CaptionService
from focal.ui.main_window import MainWindow
from focal.ui.settings_view import SettingsDialog


@pytest.fixture
def caption_catalog(tmp_path: Path) -> tuple[Store, int, Path]:
    """Create a synthetic photo catalog and reopen it through the prior revision upgrade."""
    photos = tmp_path / "photos"
    dataset(photos, 1)
    path = tmp_path / "catalog.sqlite"
    previous = Store(path)
    scan(previous, photos, tmp_path / "cache", threading.Event())
    with previous.engine.begin() as connection:
        connection.exec_driver_sql("DROP TABLE photo_captions")
        connection.exec_driver_sql(
            "UPDATE alembic_version SET version_num='0012_video_transcripts'"
        )
    previous.engine.dispose()
    store = Store(path)
    photo = store.page()[0]
    return store, photo.id, Path(photo.path)


@pytest.fixture
def caption_model(tmp_path: Path) -> tuple[CheckpointManager, list[str]]:
    """Pin generated weights and tokenizer bytes and inject the download transport."""
    weights, tokenizer = b"synthetic weights", b"synthetic tokenizer"
    companion = replace(
        BLIP_CAPTION.companions[0],
        size=len(tokenizer),
        sha256=hashlib.sha256(tokenizer).hexdigest(),
    )
    artifact = replace(
        BLIP_CAPTION,
        size=len(weights),
        sha256=hashlib.sha256(weights).hexdigest(),
        companions=(companion,),
    )
    payloads = {artifact.url: weights, companion.url: tokenizer}
    requests: list[str] = []

    def opener(request: Request, timeout: float) -> Response:
        """Serve a pinned test file without opening a network socket."""
        requests.append(request.full_url)
        return Response(payloads[request.full_url])

    return CheckpointManager(tmp_path / "models", artifact, opener), requests


def test_saved_caption_search_and_source_versions(
    caption_catalog: tuple[Store, int, Path], caption_model: tuple[CheckpointManager, list[str]]
) -> None:
    """Search reviewed text literally and preserve manual captions across source changes."""
    # Arrange
    store, photo_id, original = caption_catalog
    manager, requests = caption_model
    token = threading.Event()
    manager.install(token, lambda _: None, license_accepted=True)
    original_bytes = original.read_bytes()

    def generate(image: Image.Image, directory: Path, cancel: threading.Event) -> str:
        """Return fixed text for the test image's verified local model."""
        assert image.mode == "RGB" and directory == manager.path.parent
        return "Straße with a red umbrella 100%"

    service = CaptionService(store, manager, generate)

    # Act
    checksum, saved = service.load(photo_id)
    draft = service.draft(photo_id, checksum, token, lambda _: None)
    draft_matches = store.page(filters=SearchFilters(caption="umbrella"))

    # Assert
    assert saved is None and draft is not None and draft.model_fingerprint
    assert not draft_matches

    # Act
    service.save(photo_id, checksum, saved, draft)
    matches = store.page(filters=SearchFilters(caption="STRASSE"))
    wildcard = store.page(filters=SearchFilters(caption="99%"))
    originals_after_save = original.read_bytes()
    with store.session.begin() as session:
        session.get_one(Photo, photo_id).checksum = "new-photo-version"
    new_checksum, current = service.load(photo_id)
    stale_matches = store.page(filters=SearchFilters(caption="umbrella"))

    # Assert
    assert [photo.id for photo in matches] == [photo_id]
    assert not wildcard and not stale_matches and current is None
    assert originals_after_save == original_bytes
    assert requests == [file.url for file in manager.artifact.files]

    # Act
    service.save(photo_id, new_checksum, current, Caption("Written caption"))
    with store.session.begin() as session:
        session.get_one(Photo, photo_id).checksum = "another-photo-version"
    edited = store.page(filters=SearchFilters(caption="written"))

    # Assert
    assert [photo.id for photo in edited] == [photo_id]

    # Act / Assert
    with pytest.raises(OSError, match="changed"):
        service.save(photo_id, new_checksum, None, Caption("Overwrite"))


def test_caption_setup_and_editor_save_reviewed_text(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caption_catalog: tuple[Store, int, Path],
    caption_model: tuple[CheckpointManager, list[str]],
) -> None:
    """Install a caption preset, edit its draft, and search the saved wording through Qt."""
    # Arrange
    store, photo_id, _ = caption_catalog
    manager, requests = caption_model
    monkeypatch.setattr("focal.ui.settings_view.caption_checkpoint", lambda _: manager)
    monkeypatch.setattr("focal.ui.caption_dialog.caption_runtime_hint", lambda: "")

    def approve(
        parent: QWidget,
        title: str,
        message: str,
        buttons: QMessageBox.StandardButton,
        default: QMessageBox.StandardButton,
    ) -> QMessageBox.StandardButton:
        """Acknowledge the caption model card in place of an interactive choice."""
        assert "BSD-3-Clause" in message
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", approve)
    settings = SettingsDialog(store, tmp_path / "cache", lambda: False, lambda _: None)
    qtbot.addWidget(settings)

    # Act
    settings.show()
    qtbot.waitUntil(lambda: not settings.jobs)

    # Assert
    assert settings.caption_model_item.text() == "Not configured" and not requests

    # Act
    settings.caption_setup.click()
    qtbot.waitUntil(lambda: not settings.jobs)

    # Assert
    assert settings.caption_model_item.text() == "BLIP Base"
    assert requests == [file.url for file in manager.artifact.files]

    # Arrange
    settings.reject()
    window = MainWindow(store, tmp_path / "cache")
    window.caption_service = CaptionService(store, manager, lambda *_: "a yellow umbrella")
    qtbot.addWidget(window)

    # Act
    window.show()
    window.open_caption(photo_id)
    editor = window.caption_dialog
    assert editor is not None
    qtbot.waitUntil(lambda: editor.generate_button.isEnabled())
    editor.generate_button.click()
    qtbot.waitUntil(lambda: editor.job is None)

    # Assert
    assert editor.editor.toPlainText() == "a yellow umbrella"
    assert editor.origin.text() == "AI-generated caption"

    # Act
    editor.editor.setPlainText("a red umbrella")
    editor.save_button.click()
    qtbot.waitUntil(lambda: window.caption_dialog is None)
    qtbot.waitUntil(lambda: window.search_view.loaded_config and not window.search_view.jobs)
    window.search_view.caption.setText("red umbrella")
    window.search_view.execute_search()
    qtbot.waitUntil(lambda: window.search_view.search_job is None)
    _, saved = window.caption_service.load(photo_id)

    # Assert
    assert saved == Caption(
        "a red umbrella", f"blip-caption-v1:{manager.artifact.sha256}", edited=True
    )
    assert window.search_view.model.ranked_ids == (photo_id,)

    # Cleanup
    window.close()
    qtbot.waitUntil(lambda: not window.isVisible())


def test_blip_generates_with_local_safetensors_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run the real BLIP adapter on locally generated weights with network access blocked."""
    # Arrange
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import (
        BertTokenizerFast,
        BlipConfig,
        BlipForConditionalGeneration,
        BlipImageProcessor,
        BlipProcessor,
    )

    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ncat\n")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab))
    processor = BlipProcessor(BlipImageProcessor(size={"height": 32, "width": 32}), tokenizer)
    processor.save_pretrained(tmp_path)
    config = BlipConfig(
        vision_config=dict(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            image_size=32,
            patch_size=16,
        ),
        text_config=dict(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            vocab_size=len(tokenizer),
            bos_token_id=2,
            eos_token_id=3,
            sep_token_id=3,
            pad_token_id=0,
        ),
    )
    model = BlipForConditionalGeneration(config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.text_decoder.cls.predictions.bias[tokenizer.convert_tokens_to_ids("cat")] = 10
    model.save_pretrained(tmp_path, safe_serialization=True)

    def no_network(*args: object, **kwargs: object) -> NoReturn:
        """Fail the test if local caption generation tries to connect to a host."""
        raise AssertionError("Caption generation attempted network access")

    monkeypatch.setattr(socket.socket, "connect", no_network)

    # Act
    caption = generate_blip_caption(Image.new("RGB", (32, 32)), tmp_path, threading.Event())

    # Assert
    assert caption.split() == ["cat"] * 40
