"""Optional real ONNX runtime smoke test using generated constants, never real weights."""

from __future__ import annotations

import socket
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

import pytest
from PIL import Image

from focal.ai.models import FaceConfig, InsightFaceProvider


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
    faces = provider.detect(Image.new("RGB", (640, 640)))

    # Assert
    assert len(faces) == 1
    assert len(faces[0].embedding) == 512
    assert faces[0].score == pytest.approx(0.95)
    assert 0 < faces[0].box[0] < faces[0].box[2] < 1
    assert provider.model_id.startswith("insightface:")
    assert (
        InsightFaceProvider(replace(config, detection_threshold=0.6)).model_id != provider.model_id
    )
