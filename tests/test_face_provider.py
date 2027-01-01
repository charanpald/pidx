"""Optional real ONNX runtime smoke test using generated constants, never real weights."""

from __future__ import annotations

import socket
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

import pytest
from PIL import Image

from focal.ai.model_catalog import ADAFACE_PRESET_ID
from focal.ai.models import CoverPose, FaceConfig, InsightFaceProvider, estimate_cover_pose


@pytest.mark.parametrize(
    ("landmarks", "expected"),
    [
        ([(30, 30), (70, 30), (50, 49), (36, 66), (64, 66)], CoverPose.FRONTAL),
        ([(30, 30), (70, 30), (65, 49), (36, 66), (64, 66)], CoverPose.NOT_FRONTAL),
        ([(30, 30), (70, 52), (50, 59), (36, 76), (64, 76)], CoverPose.NOT_FRONTAL),
        ([(30, 62), (70, 62), (50, 49), (36, 30), (64, 30)], CoverPose.NOT_FRONTAL),
        ([(30, 30)] * 5, CoverPose.UNKNOWN),
    ],
)
def test_cover_pose_prefers_upright_centered_landmarks(
    landmarks: list[tuple[float, float]], expected: CoverPose
) -> None:
    """Distinguish frontal faces from sideways, tilted and uninformative landmark sets."""
    # Arrange
    detector_points = tuple(landmarks)

    # Act
    pose = estimate_cover_pose(detector_points)

    # Assert
    assert pose == expected


def test_explicit_local_onnx_models_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify explicit local onnx models without network."""

    # Arrange
    np = pytest.importorskip("numpy")
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("insightface")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    def model(path: Path, input_shape: list[int], arrays: list[Any]) -> None:
        """Write an ONNX fixture containing generated constant outputs only."""
        nodes, outputs = [], []
        for index, array in enumerate(arrays):
            name = f"output_{index}"
            nodes.append(
                helper.make_node("Constant", [], [name], value=numpy_helper.from_array(array))
            )
            outputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, array.shape))
        graph = helper.make_graph(
            nodes,
            "focal-synthetic",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, input_shape)],
            outputs,
        )
        value = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        value.ir_version = 8
        onnx.save(value, path)

    scores = [np.zeros((count, 1), dtype=np.float32) for count in (12800, 3200, 800)]
    boxes = [np.zeros((count, 4), dtype=np.float32) for count in (12800, 3200, 800)]
    points = [np.zeros((count, 10), dtype=np.float32) for count in (12800, 3200, 800)]
    index = (40 * 80 + 40) * 2
    scores[0][index] = 0.95
    boxes[0][index] = [4, 5, 4, 5]
    points[0][index] = [-2, -2, 2, -2, 0, 0, -1.5, 2, 1.5, 2]
    detector = tmp_path / "detector.onnx"
    recognizer = tmp_path / "recognizer.onnx"
    model(detector, [1, 3, 640, 640], scores + boxes + points)
    model(recognizer, [1, 3, 112, 112], [np.ones((1, 512), dtype=np.float32)])

    def no_network(*args: Any, **kwargs: Any) -> NoReturn:
        """Reject attempted network access while exercising locally generated models."""
        raise AssertionError("Inference must not access the network")

    monkeypatch.setattr(socket, "create_connection", no_network)

    # Act
    monkeypatch.setattr(socket.socket, "connect", no_network)
    config = FaceConfig(
        enabled=True,
        detector=str(detector),
        recognizer=str(recognizer),
        license_accepted=True,
        license_note="Generated constant tensors for testing, no model weights",
    )
    provider = InsightFaceProvider(config)
    image = Image.new("RGB", (640, 640))
    faces = provider.detect(image)
    poses = provider.detect_cover_poses(image)

    # Assert
    assert len(faces) == 1
    assert len(faces[0].embedding) == 512
    assert faces[0].score == pytest.approx(0.95)
    assert poses == [(faces[0].box, CoverPose.FRONTAL)]
    assert faces[0].cover_pose == CoverPose.FRONTAL
    assert 0 < faces[0].box[0] < faces[0].box[2] < 1
    assert provider.model_id.startswith("insightface:")
    assert (
        InsightFaceProvider(replace(config, detection_threshold=0.6)).model_id != provider.model_id
    )

    # Arrange
    detail_provider = InsightFaceProvider(replace(config, small_face_detection=True))
    group_photo = Image.new("RGB", (1280, 1280))

    # Act
    standard_group = provider.detect(group_photo)
    detailed_group = detail_provider.detect(group_photo)
    detailed_poses = detail_provider.detect_cover_poses(group_photo)
    small_image_faces = detail_provider.detect(image)
    overlapping_passes = detail_provider.detect(Image.new("RGB", (640, 641)))

    # Assert
    assert detail_provider.model_id != provider.model_id
    assert small_image_faces == faces
    assert len(standard_group) == 1 and len(detailed_group) == 5
    assert len(overlapping_passes) == 2
    assert standard_group[0] in detailed_group
    assert [(face.box, face.cover_pose) for face in detailed_group] == detailed_poses
    centers = {
        tuple(round((box[i] + box[i + 2]) / 2, 2) for i in (0, 1)) for box, _ in detailed_poses
    }
    assert centers == {(0.5, 0.5), (0.3, 0.3), (0.7, 0.3), (0.3, 0.7), (0.7, 0.7)}

    # Arrange
    color_model = tmp_path / "bgr-test.onnx"
    graph = helper.make_graph(
        [
            helper.make_node("ReduceMean", ["image"], ["colors"], axes=[2, 3], keepdims=0),
            helper.make_node("Gather", ["colors", "channels"], ["embedding"], axis=1),
        ],
        "synthetic-bgr-embedding",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 112, 112])],
        [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [1, 512])],
        [numpy_helper.from_array(np.array([0, 1, 2] + [0] * 509), name="channels")],
    )
    value = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    value.ir_version = 8
    onnx.save(value, color_model)
    color_image = Image.new("RGB", (640, 640), (30, 120, 240))
    adaface_config = replace(config, recognizer=str(color_model))

    # Act
    adaface = InsightFaceProvider(replace(adaface_config, preset=ADAFACE_PRESET_ID))
    adaface_faces = adaface.detect(color_image)
    arcface = InsightFaceProvider(adaface_config)

    # Assert
    assert len(adaface_faces) == 1
    assert len(adaface_faces[0].embedding) == 512
    assert adaface_faces[0].embedding[:3] == pytest.approx(
        tuple((channel - 127.5) / 127.5 for channel in (240, 120, 30)), abs=1e-4
    )
    assert adaface.model_id != arcface.model_id
