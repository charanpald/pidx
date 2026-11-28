"""Exercise real OpenCLIP/Torch with a tiny generated checkpoint and no downloads."""

from __future__ import annotations

import hashlib
import json
import socket
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

import pytest
from PIL import Image

from focal.ai import embeddings
from focal.ai.embeddings import OpenCLIPProvider, SemanticConfig
from focal.ai.model_catalog import CLIP_CHECKPOINTS, CheckpointArtifact


@pytest.mark.parametrize("preset", CLIP_CHECKPOINTS, ids=lambda preset: preset.id)
def test_real_openclip_adapter_uses_local_paired_encoders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preset: CheckpointArtifact
) -> None:
    """Verify real openclip adapter uses local paired encoders."""

    # Arrange
    torch = pytest.importorskip("torch")
    open_clip = pytest.importorskip("open_clip")
    safetensors = pytest.importorskip("safetensors.torch")
    torch.set_num_threads(2)
    configuration = tmp_path / "imgTiny.json"
    configuration.write_text(
        json.dumps(
            dict(
                embed_dim=8,
                vision_cfg=dict(image_size=16, layers=1, width=32, head_width=8, patch_size=4),
                text_cfg=dict(context_length=77, vocab_size=49408, width=32, heads=4, layers=1),
            )
        )
    )
    open_clip.add_model_config(configuration)
    factory = open_clip.create_model_and_transforms
    model, _, _ = factory("imgTiny", pretrained=None, load_weights=False)
    checkpoint = tmp_path / "generated.safetensors"
    safetensors.save_file(model.state_dict(), str(checkpoint))
    synthetic = replace(preset, sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    monkeypatch.setattr(embeddings, "CLIP_CHECKPOINTS", (synthetic,))

    def local_factory(name: str, **kwargs: Any) -> Any:
        """Construct generated local OpenCLIP weights without a pretrained initializer."""
        assert name == preset.architecture
        assert kwargs["image_mean"] == preset.image_mean
        assert kwargs["image_std"] == preset.image_std
        assert kwargs["pretrained"] is None and not kwargs["load_weights"]
        assert not kwargs["pretrained_image"] and not kwargs["pretrained_text"]
        return factory("imgTiny", **kwargs)

    monkeypatch.setattr(open_clip, "create_model_and_transforms", local_factory)

    def no_network(*args: Any, **kwargs: Any) -> NoReturn:
        """Reject attempted network access while exercising locally generated models."""
        raise AssertionError("Local inference attempted network access")

    monkeypatch.setattr(socket, "create_connection", no_network)

    # Act
    monkeypatch.setattr(socket.socket, "connect", no_network)
    provider = OpenCLIPProvider(
        SemanticConfig(
            enabled=True,
            architecture=preset.architecture,
            checkpoint=str(checkpoint),
            license_accepted=True,
            license_note="Randomly initialized synthetic test parameters",
        )
    )
    image = provider.encode_image(Image.new("RGB", (32, 20), "blue"))
    text = provider.encode_text(["a beach", "mountains"])

    # Assert
    assert len(image) == 8 and len(text) == 2 and all(len(item) == 8 for item in text)
    assert sum(value * value for value in image) == pytest.approx(1.0)
    assert all(sum(value * value for value in item) == pytest.approx(1.0) for item in text)
    assert provider.model_id.startswith("openclip:")
