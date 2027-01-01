"""Paired local OpenCLIP encoders; importing this module never imports Torch."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from PIL import Image

from focal.ai.clustering import normalize
from focal.ai.model_catalog import CLIP_CHECKPOINTS
from focal.database.store import Setting, Store

ARCHITECTURES = tuple(artifact.architecture for artifact in CLIP_CHECKPOINTS)
DEFAULT_VOCABULARY = (
    "Beach",
    "Mountain",
    "Dog",
    "Cat",
    "Car",
    "Portrait",
    "Landscape",
    "Food",
    "Architecture",
    "Sunset",
    "Snow",
    "Forest",
    "Flowers",
    "Birthday",
    "City",
)


class EmbeddingProvider(Protocol):
    """Define paired local image/text encoding within one model fingerprint."""

    model_id: str

    def encode_image(self, image: Image.Image) -> tuple[float, ...]:
        """Encode the synthetic image into a deterministic test embedding."""
        ...

    def encode_text(self, texts: list[str]) -> list[tuple[float, ...]]:
        """Encode the supplied concepts into deterministic test embeddings."""
        ...


@dataclass(frozen=True)
class SemanticConfig:
    """Describe paired encoder settings and protected AI-tag suggestion preferences."""

    enabled: bool = False
    architecture: str = "ViT-B-32"
    checkpoint: str = ""
    license_accepted: bool = False
    license_note: str = ""
    device: str = "CPU"
    auto_tags: bool = True
    vocabulary: tuple[str, ...] = DEFAULT_VOCABULARY
    tag_threshold: float = 0.28
    max_tags: int = 5

    def validate(self) -> None:
        """Reject configuration values outside supported ranges and required local-file constraints."""
        if self.architecture not in ARCHITECTURES or self.device not in {"CPU", "CUDA"}:
            raise ValueError("Choose a supported CLIP architecture and CPU/CUDA device")
        if (
            not -1 <= self.tag_threshold <= 1
            or type(self.max_tags) is not int
            or not 1 <= self.max_tags <= 20
        ):
            raise ValueError("Tag similarity must be -1 to 1 and maximum tags 1 to 20")
        if not 1 <= len(self.vocabulary) <= 500 or any(
            not s.strip() or len(s) > 100 for s in self.vocabulary
        ):
            raise ValueError("Enter 1–500 tag names, each 1–100 characters")
        if len({s.casefold() for s in self.vocabulary}) != len(self.vocabulary):
            raise ValueError("Tag vocabulary must not contain duplicate names")
        if self.enabled:
            path = Path(self.checkpoint).expanduser()
            if not path.is_absolute() or path.suffix != ".safetensors" or not path.is_file():
                raise ValueError("Select an existing local safetensors checkpoint")
            if not self.license_accepted or not self.license_note.strip():
                raise ValueError("Record and acknowledge the checkpoint license")

    def tag_signature(self) -> str:
        """Fingerprint vocabulary and thresholds that determine unreviewed tag suggestions."""
        return hashlib.sha256(
            json.dumps(
                [
                    self.auto_tags,
                    self.vocabulary,
                    self.tag_threshold,
                    self.max_tags,
                    "a photo of {}",
                    "current-model-tag-cache-v2",
                ]
            ).encode()
        ).hexdigest()


def load_semantic_config(store: Store) -> SemanticConfig:
    """Read persisted paired-encoder preferences or return disabled offline defaults."""
    with store.session() as session:
        setting = session.get(Setting, "semantic")
        values = json.loads(setting.value) if setting else {}
        if "vocabulary" in values:
            values["vocabulary"] = tuple(values["vocabulary"])
        return SemanticConfig(**values)


def save_semantic_config(store: Store, config: SemanticConfig) -> None:
    """Validate and persist paired-encoder and suggestion preferences."""
    config.validate()
    with store.session.begin() as session:
        session.merge(Setting(key="semantic", value=json.dumps(asdict(config))))


def missing_semantic_dependencies() -> list[str]:
    """Report unavailable optional semantic-runtime modules without loading weights."""
    return [
        name
        for name in ("open_clip", "torch", "safetensors")
        if importlib.util.find_spec(name) is None
    ]


class SemanticCUDAUnavailable(ValueError):
    """Report that PyTorch cannot use the configured CUDA device."""


class OpenCLIPProvider:
    """Load explicit local safetensors and the bundled tokenizer without implicit downloads."""

    def __init__(self, config: SemanticConfig) -> None:
        """Load the acknowledged local paired checkpoint without implicit pretrained downloads."""
        config.validate()
        if not config.enabled:
            raise ValueError("Semantic search is disabled")
        try:
            import open_clip
            import torch
            from safetensors.torch import load_file
        except (ImportError, OSError) as error:
            raise RuntimeError(
                "Install the optional semantic dependencies; see docs/SEARCH.md"
            ) from error
        torch.set_num_threads(2)
        device = "cpu" if config.device == "CPU" else "cuda"
        if device == "cuda" and not torch.cuda.is_available():
            reason = (
                "PyTorch is a CPU-only build."
                if torch.version.cuda is None
                else "PyTorch cannot access an NVIDIA GPU through the installed driver."
            )
            raise SemanticCUDAUnavailable(reason)
        path = Path(config.checkpoint).expanduser().resolve(strict=True)
        before = path.stat()
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        checkpoint_digest = digest.hexdigest()
        preset = next(
            (
                artifact
                for artifact in CLIP_CHECKPOINTS
                if artifact.architecture == config.architecture
                and artifact.sha256 == checkpoint_digest
            ),
            None,
        )
        image_mean = preset.image_mean if preset else None
        image_std = preset.image_std if preset else None
        # Native ViT configs and bundled BPE tokenizer only. No hf-hub/timm pretrained initializers.
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            config.architecture,
            pretrained=None,
            load_weights=False,
            pretrained_image=False,
            pretrained_text=False,
            device="cpu",
            image_mean=image_mean,
            image_std=image_std,
        )
        self.model.load_state_dict(load_file(str(path), device="cpu"), strict=True, assign=True)
        self.model.eval().to(device)
        self.tokenizer = open_clip.get_tokenizer(config.architecture)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise OSError("Checkpoint changed while loading; retry with a stable local file")
        self.device = device
        self.torch = torch
        identity: list[object] = [
            "focal-clip-v1",
            config.architecture,
            checkpoint_digest,
            importlib.metadata.version("open_clip_torch"),
        ]
        if image_mean is not None or image_std is not None:
            identity.append((image_mean, image_std))
        self.model_id = "openclip:" + hashlib.sha256(json.dumps(identity).encode()).hexdigest()

    def encode_image(self, image: Image.Image) -> tuple[float, ...]:
        """Encode the synthetic image into a deterministic test embedding."""
        with self.torch.inference_mode():
            tensor = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
            vector = self.model.encode_image(tensor).float().cpu().reshape(-1).tolist()
        return normalize(vector)

    def encode_text(self, texts: list[str]) -> list[tuple[float, ...]]:
        """Encode the supplied concepts into deterministic test embeddings."""
        result: list[tuple[float, ...]] = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), 32):
                tokens = self.tokenizer(texts[start : start + 32]).to(self.device)
                vectors = self.model.encode_text(tokens).float().cpu().tolist()
                result.extend(normalize(vector) for vector in vectors)
        return result
