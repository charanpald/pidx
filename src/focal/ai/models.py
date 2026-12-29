"""Local model configuration and a replaceable inference interface."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from PIL import Image

from focal.database.store import Setting, Store


@dataclass(frozen=True)
class Detection:
    # Coordinates are fractions of the EXIF-oriented image, not raw sensor pixels.
    """Return a normalized face box, embedding, and provider detection score."""

    box: tuple[float, float, float, float]
    embedding: tuple[float, ...]
    score: float


class FaceProvider(Protocol):
    """Define the local, fingerprinted face-inference interface for replaceable providers."""

    model_id: str

    def detect(self, image: Image.Image) -> list[Detection]:
        """Return deterministic face boxes and embeddings for the synthetic image."""
        ...


@dataclass(frozen=True)
class FaceConfig:
    """Describe explicit local weights, license acknowledgement, and grouping preferences."""

    enabled: bool = False
    detector: str = ""
    recognizer: str = ""
    license_accepted: bool = False
    license_note: str = ""
    similarity: float = 0.65
    detection_threshold: float = 0.5
    device: str = "CPU"
    preset: str = "custom"
    minimum_faces: int = 3

    def validate(self) -> None:
        """Reject configuration values outside supported ranges and required local-file constraints."""
        if type(self.minimum_faces) is not int or not 1 <= self.minimum_faces <= 10000:
            raise ValueError("Minimum faces per person must be an integer between 1 and 10000")
        if not 0.1 <= self.similarity <= 0.99 or not 0.1 <= self.detection_threshold <= 0.99:
            raise ValueError("Similarity and detection thresholds must be between 0.1 and 0.99")
        if self.device not in {"CPU", "CUDA"}:
            raise ValueError("Choose CPU or CUDA")
        if self.enabled:
            if not self.license_accepted or not self.license_note.strip():
                raise ValueError("Review both model licenses and record their source/terms first")
            for filename in (self.detector, self.recognizer):
                path = Path(filename).expanduser()
                if not path.is_absolute() or path.suffix.lower() != ".onnx" or not path.is_file():
                    raise ValueError("Select existing absolute paths to local ONNX model files")


def load_config(store: Store) -> FaceConfig:
    """Read persisted face-provider settings or return disabled offline defaults."""
    with store.session() as session:
        setting = session.get(Setting, "faces")
        return FaceConfig(**json.loads(setting.value)) if setting else FaceConfig()


def save_config(store: Store, config: FaceConfig) -> None:
    """Validate explicit local model settings and retain them in the catalog."""
    config.validate()
    with store.session.begin() as session:
        session.merge(Setting(key="faces", value=json.dumps(asdict(config))))


def missing_dependencies() -> list[str]:
    """Report optional face-runtime modules that are unavailable locally."""
    return [
        name
        for name in ("insightface", "onnxruntime", "cv2", "numpy")
        if importlib.util.find_spec(name) is None
    ]


class InsightFaceProvider:
    """Load explicit ONNX files, never FaceAnalysis/model-pack automatic downloads."""

    def __init__(self, config: FaceConfig) -> None:
        """Load acknowledged explicit local ONNX weights with telemetry disabled."""
        config.validate()
        if not config.enabled:
            raise ValueError("Face recognition is disabled")
        try:
            import onnx as onnx_definition
            import onnxruntime as ort
            from insightface import model_zoo
        except (ImportError, OSError) as error:
            raise RuntimeError(
                "Install pidx's optional 'faces' dependencies; see docs/FACES.md"
            ) from error
        ort.disable_telemetry_events()
        provider = "CPUExecutionProvider" if config.device == "CPU" else "CUDAExecutionProvider"
        if provider not in ort.get_available_providers():
            raise RuntimeError(
                f"{provider} is unavailable; choose CPU or install the matching runtime"
            )
        if config.device == "CUDA":
            preload = getattr(ort, "preload_dlls", None)
            if preload is not None:
                preload(msvc=False)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        providers = [provider] if config.device == "CPU" else [provider, "CPUExecutionProvider"]
        paths = [
            Path(config.detector).expanduser().resolve(strict=True),
            Path(config.recognizer).expanduser().resolve(strict=True),
        ]
        fingerprints = []
        for path in paths:
            definition = onnx_definition.load_model(str(path), load_external_data=False)
            if any(tensor.external_data for tensor in definition.graph.initializer):
                raise ValueError(
                    "Use self-contained ONNX files; external tensor files are unsupported"
                )
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            fingerprints.append(digest.hexdigest())
        version = importlib.metadata.version("insightface")
        self.model_id = (
            "insightface:"
            + hashlib.sha256(
                json.dumps(
                    ["focal-faces-v1", version, fingerprints, config.detection_threshold, 640]
                ).encode()
            ).hexdigest()
        )
        # Explicit .onnx filenames bypass InsightFace's model-name download path.
        self.detector = model_zoo.get_model(
            str(paths[0]), download=False, providers=providers, sess_options=options
        )
        self.recognizer = model_zoo.get_model(
            str(paths[1]), download=False, providers=providers, sess_options=options
        )
        if (
            getattr(self.detector, "taskname", None) != "detection"
            or getattr(self.recognizer, "taskname", None) != "recognition"
        ):
            raise ValueError(
                "Select a supported InsightFace detector and ArcFace recognition model"
            )
        if config.device == "CUDA" and any(
            provider not in model.session.get_providers()
            for model in (self.detector, self.recognizer)
        ):
            raise RuntimeError(
                "CUDA was requested but could not initialize. Check the NVIDIA driver and "
                "the CUDA and cuDNN versions required by ONNX Runtime."
            )
        context = -1 if config.device == "CPU" else 0
        self.detector.prepare(context, input_size=(640, 640), det_thresh=config.detection_threshold)
        self.recognizer.prepare(context)

    def detect(self, image: Image.Image) -> list[Detection]:
        """Return deterministic face boxes and embeddings for the synthetic image."""
        import numpy as np
        from insightface.utils.face_align import norm_crop

        pixels = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        boxes, landmarks = self.detector.detect(pixels, max_num=0)
        if len(boxes) and landmarks is None:
            raise ValueError("Detector must provide five facial landmarks for alignment")
        result = []
        for box, points in zip(boxes, landmarks if landmarks is not None else [], strict=True):
            crop = norm_crop(pixels, landmark=points, image_size=self.recognizer.input_size[0])
            vector = self.recognizer.get_feat(crop).reshape(-1)
            result.append(
                Detection(
                    (
                        float(box[0] / image.width),
                        float(box[1] / image.height),
                        float(box[2] / image.width),
                        float(box[3] / image.height),
                    ),
                    tuple(float(value) for value in vector),
                    float(box[4]),
                )
            )
        return result
