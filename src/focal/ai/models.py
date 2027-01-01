"""Local model configuration and a replaceable inference interface."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import IntEnum
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from PIL import Image

from focal.ai.model_catalog import ADAFACE_PRESET_ID
from focal.database.store import Setting, Store

if TYPE_CHECKING:
    import numpy as np
    import onnxruntime as ort
    from numpy.typing import NDArray

type FaceBox = tuple[float, float, float, float]
DETECTOR_INPUT_SIZE = 640


class CoverPose(IntEnum):
    """Rank cover pose estimates from turned or tilted through upright and frontal."""

    NOT_FRONTAL = 0
    UNKNOWN = 1
    FRONTAL = 2


def estimate_cover_pose(landmarks: Sequence[tuple[float, float]]) -> CoverPose:
    """Estimate upright frontal pose from five detector landmarks in oriented image pixels."""
    if len(landmarks) != 5 or not all(math.isfinite(v) for point in landmarks for v in point):
        return CoverPose.UNKNOWN
    left_eye, right_eye, nose, left_mouth, right_mouth = landmarks
    eye_dx, eye_dy = right_eye[0] - left_eye[0], right_eye[1] - left_eye[1]
    eye_distance = math.hypot(eye_dx, eye_dy)
    if eye_distance <= 1:
        return CoverPose.UNKNOWN
    if eye_dx <= 0 or abs(eye_dy) > eye_dx * 0.36:
        return CoverPose.NOT_FRONTAL
    eye_x, eye_y = (left_eye[0] + right_eye[0]) / 2, (left_eye[1] + right_eye[1]) / 2
    mouth_x = (left_mouth[0] + right_mouth[0]) / 2 - eye_x
    mouth_y = (left_mouth[1] + right_mouth[1]) / 2 - eye_y
    nose_x, nose_y = nose[0] - eye_x, nose[1] - eye_y
    # Project onto the eye line and its perpendicular to account for mild head tilt.
    mouth_depth = (mouth_y * eye_dx - mouth_x * eye_dy) / eye_distance
    nose_depth = (nose_y * eye_dx - nose_x * eye_dy) / eye_distance
    nose_offset = abs(nose_x * eye_dx + nose_y * eye_dy) / eye_distance
    if mouth_depth <= 0 or not 0.2 * mouth_depth <= nose_depth <= 0.8 * mouth_depth:
        return CoverPose.NOT_FRONTAL
    return CoverPose.FRONTAL if nose_offset <= 0.2 * eye_distance else CoverPose.NOT_FRONTAL


@dataclass(frozen=True)
class Detection:
    """Carry an EXIF-oriented normalized face box, embedding, score and optional pose estimate."""

    box: FaceBox
    embedding: tuple[float, ...]
    score: float
    cover_pose: CoverPose = CoverPose.UNKNOWN


class FaceProvider(Protocol):
    """Define the local, fingerprinted face-inference interface for replaceable providers."""

    model_id: str

    def detect(self, image: Image.Image) -> list[Detection]:
        """Return deterministic face boxes and embeddings for the synthetic image."""
        ...


@runtime_checkable
class CoverPoseProvider(FaceProvider, Protocol):
    """Offer detector-only pose estimates for existing, compatible face records."""

    def detect_cover_poses(self, image: Image.Image) -> list[tuple[FaceBox, CoverPose]]:
        """Return normalized face boxes and pose estimates without producing embeddings."""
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
    small_face_detection: bool = False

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


class AdaFaceEncoder:
    """Encode an aligned BGR face with the local AdaFace IR-101 ONNX export."""

    input_size = (112, 112)

    def __init__(self, session: ort.InferenceSession) -> None:
        """Bind the preset's single image input and embedding output."""
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs) != 1 or inputs[0].shape[1:] != [3, 112, 112] or len(outputs) != 1:
            raise ValueError("AdaFace requires a 112 × 112 three-channel input and one output")
        self.session = session
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name

    def get_feat(self, crop: NDArray[np.uint8]) -> NDArray[np.float32]:
        """Normalize in BGR order and return the 512-dimensional embedding."""
        import cv2
        import numpy as np

        blob = cv2.dnn.blobFromImage(
            crop, 1.0 / 127.5, self.input_size, (127.5, 127.5, 127.5), swapRB=False
        )
        embedding = self.session.run([self.output_name], {self.input_name: blob})[0]
        if not isinstance(embedding, np.ndarray) or embedding.shape != (1, 512):
            raise ValueError("AdaFace returned an unexpected embedding shape")
        return embedding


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
        self.small_face_detection = config.small_face_detection
        uses_adaface = config.preset == ADAFACE_PRESET_ID
        fingerprint: list[object] = [
            "focal-faces-v1",
            version,
            fingerprints,
            config.detection_threshold,
            DETECTOR_INPUT_SIZE,
        ]
        if self.small_face_detection:
            fingerprint.append("overlapping-tiles-v1")
        if uses_adaface:
            fingerprint.append("adaface-bgr-v1")
        self.model_id = (
            "insightface:" + hashlib.sha256(json.dumps(fingerprint).encode()).hexdigest()
        )
        # Explicit .onnx filenames bypass InsightFace's model-name download path.
        self.detector = model_zoo.get_model(
            str(paths[0]), download=False, providers=providers, sess_options=options
        )
        if getattr(self.detector, "taskname", None) != "detection":
            raise ValueError("Select a supported InsightFace detector")
        context = -1 if config.device == "CPU" else 0
        if uses_adaface:
            self.recognizer = AdaFaceEncoder(
                ort.InferenceSession(str(paths[1]), sess_options=options, providers=providers)
            )
        else:
            recognizer = model_zoo.get_model(
                str(paths[1]), download=False, providers=providers, sess_options=options
            )
            if getattr(recognizer, "taskname", None) != "recognition":
                raise ValueError("Select a supported ArcFace recognition model")
            recognizer.prepare(context)
            self.recognizer = recognizer
        if config.device == "CUDA" and any(
            provider not in model.session.get_providers()
            for model in (self.detector, self.recognizer)
        ):
            raise RuntimeError(
                "CUDA was requested but could not initialize. Check the NVIDIA driver and "
                "the CUDA and cuDNN versions required by ONNX Runtime."
            )
        self.detector.prepare(
            context,
            input_size=(DETECTOR_INPUT_SIZE, DETECTOR_INPUT_SIZE),
            det_thresh=config.detection_threshold,
        )

    def detect(self, image: Image.Image) -> list[Detection]:
        """Return face boxes, aligned embeddings and pose estimates from local inference."""
        from insightface.utils.face_align import norm_crop

        pixels, locations = self._locate(image)
        result = []
        for box, score, points in locations:
            crop = norm_crop(pixels, landmark=points, image_size=self.recognizer.input_size[0])
            vector = self.recognizer.get_feat(crop).reshape(-1)
            pose = estimate_cover_pose([(float(x), float(y)) for x, y in points])
            result.append(Detection(box, tuple(float(value) for value in vector), score, pose))
        return result

    def detect_cover_poses(self, image: Image.Image) -> list[tuple[FaceBox, CoverPose]]:
        """Estimate cover pose from detector landmarks without recomputing embeddings."""
        _, locations = self._locate(image)
        return [
            (box, estimate_cover_pose([(float(x), float(y)) for x, y in points]))
            for box, _, points in locations
        ]

    def _locate(
        self, image: Image.Image
    ) -> tuple[NDArray[np.uint8], list[tuple[FaceBox, float, NDArray[np.float32]]]]:
        """Run the configured detector and retain pixel landmarks for recognition or pose."""
        import numpy as np

        pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)[:, :, ::-1].copy()
        boxes, landmarks = self._detect_pixels(pixels)
        if self.small_face_detection and max(image.size) > DETECTOR_INPUT_SIZE:
            boxes, landmarks = self._detect_small_faces(pixels, boxes, landmarks)
        locations: list[tuple[FaceBox, float, NDArray[np.float32]]] = []
        for box, points in zip(boxes, landmarks, strict=True):
            normalized_box = (
                float(box[0] / image.width),
                float(box[1] / image.height),
                float(box[2] / image.width),
                float(box[3] / image.height),
            )
            locations.append((normalized_box, float(box[4]), points))
        return pixels, locations

    def _detect_pixels(
        self, pixels: NDArray[np.uint8]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Run one detector pass in the supplied image's pixel coordinate space."""
        import numpy as np

        boxes, landmarks = self.detector.detect(pixels, max_num=0)
        if landmarks is None:
            if len(boxes):
                raise ValueError("Detector must provide five facial landmarks for alignment")
            landmarks = np.empty((0, 5, 2), dtype=np.float32)
        return boxes, landmarks

    def _detect_small_faces(
        self,
        pixels: NDArray[np.uint8],
        full_boxes: NDArray[np.float32],
        full_landmarks: NDArray[np.float32],
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Merge the full-image pass with up to four overlapping tiles before embedding faces."""
        import numpy as np

        height, width = pixels.shape[:2]
        # Two tiles cover each large axis with roughly 20% overlap. Small axes need no split.
        tile_width = math.ceil(width * 0.6) if width > DETECTOR_INPUT_SIZE else width
        tile_height = math.ceil(height * 0.6) if height > DETECTOR_INPUT_SIZE else height
        x_offsets = (0, width - tile_width) if tile_width < width else (0,)
        y_offsets = (0, height - tile_height) if tile_height < height else (0,)
        box_batches = [full_boxes]
        landmark_batches = [full_landmarks]
        for top in y_offsets:
            for left in x_offsets:
                bottom, right = top + tile_height, left + tile_width
                boxes, landmarks = self._detect_pixels(pixels[top:bottom, left:right])
                # A neighbouring tile or the full-image pass has context for these faces.
                keep = (
                    ((left == 0) | (boxes[:, 0] > 0))
                    & ((top == 0) | (boxes[:, 1] > 0))
                    & ((right == width) | (boxes[:, 2] < tile_width - 1))
                    & ((bottom == height) | (boxes[:, 3] < tile_height - 1))
                )
                box_batches.append(
                    boxes[keep] + np.array([left, top, left, top, 0], dtype=np.float32)
                )
                landmark_batches.append(landmarks[keep] + np.array([left, top], dtype=np.float32))
        boxes = np.concatenate(box_batches)
        landmarks = np.concatenate(landmark_batches)
        indices = self.detector.nms(boxes)
        return boxes[indices], landmarks[indices]
