"""Letterboxing, YOLO decoding, NMS and the demo ONNX model."""

from __future__ import annotations

import numpy as np
import pytest

from visionstudio.core.geometry import Detection
from visionstudio.inference.detector import ModelError, OnnxDetector
from visionstudio.inference.postprocess import (
    decode_predictions,
    letterbox,
    nms,
    scale_boxes,
)


def test_letterbox_16x9_to_square():
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    padded, ratio, pad = letterbox(image, (640, 640))
    assert padded.shape == (640, 640, 3)
    assert ratio == pytest.approx(0.5)
    assert pad == (0, 140)


def test_letterbox_identity_when_same_size():
    image = np.zeros((640, 640, 3), dtype=np.uint8)
    padded, ratio, pad = letterbox(image, (640, 640))
    assert padded.shape == image.shape
    assert ratio == pytest.approx(1.0)
    assert pad == (0, 0)


def test_scale_boxes_removes_padding():
    boxes = np.array([[0, 140, 640, 500]], dtype=np.float32)
    scaled = scale_boxes(boxes, 0.5, (0, 140), (720, 1280))
    assert scaled[0, 0] == pytest.approx(0)
    assert scaled[0, 1] == pytest.approx(0)
    assert scaled[0, 2] == pytest.approx(1280)
    assert scaled[0, 3] == pytest.approx(720)


def test_class_aware_nms_keeps_different_classes():
    boxes = np.array(
        [[10, 10, 100, 100], [12, 12, 102, 102], [10, 10, 100, 100]], dtype=np.float32
    )
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    labels = np.array([0, 0, 1], dtype=np.int32)
    keep = nms(boxes, scores, labels, 0.5)
    assert set(keep.tolist()) == {0, 2}


def test_decode_raw_yolov8_output():
    prediction = np.zeros((1, 5, 3), dtype=np.float32)
    prediction[0, :, 0] = [320, 320, 100, 100, 0.9]
    prediction[0, :, 1] = [322, 321, 100, 100, 0.8]
    prediction[0, :, 2] = [100, 100, 50, 50, 0.2]
    detections = decode_predictions(
        prediction,
        confidence=0.5,
        iou_threshold=0.5,
        num_classes=1,
        input_size=(640, 640),
        ratio=1.0,
        pad=(0, 0),
        original_shape=(640, 640),
    )
    assert len(detections) == 1
    assert detections[0].label_id == 0
    assert detections[0].confidence == pytest.approx(0.9, abs=1e-5)
    assert detections[0].x1 == pytest.approx(270, abs=0.5)


def test_decode_raw_transposed_layout():
    prediction = np.zeros((1, 3, 5), dtype=np.float32)
    prediction[0, 0] = [100, 100, 60, 40, 0.95]
    detections = decode_predictions(
        prediction,
        confidence=0.4,
        iou_threshold=0.5,
        num_classes=1,
        input_size=(640, 640),
        ratio=1.0,
        pad=(0, 0),
        original_shape=(640, 640),
    )
    assert len(detections) == 1
    assert detections[0].width == pytest.approx(60, abs=0.5)


def test_decode_nms_output_normalized_coordinates():
    prediction = np.array(
        [[[0.1, 0.2, 0.5, 0.6, 0.9, 1], [0.0, 0.0, 0.1, 0.1, 0.2, 0]]], dtype=np.float32
    )
    detections = decode_predictions(
        prediction,
        confidence=0.35,
        iou_threshold=0.5,
        num_classes=2,
        input_size=(640, 640),
        ratio=1.0,
        pad=(0, 0),
        original_shape=(100, 200),
    )
    assert len(detections) == 1
    detection = detections[0]
    assert detection.label_id == 1
    assert detection.x1 == pytest.approx(20, abs=0.01)
    assert detection.y2 == pytest.approx(60, abs=0.01)


def test_decode_nms_output_letterboxed_coordinates():
    prediction = np.array([[[100, 200, 300, 400, 0.9, 1]]], dtype=np.float32)
    detections = decode_predictions(
        prediction,
        confidence=0.35,
        iou_threshold=0.5,
        num_classes=2,
        input_size=(640, 640),
        ratio=0.5,
        pad=(0, 140),
        original_shape=(720, 1280),
    )
    assert len(detections) == 1
    assert detections[0].x1 == pytest.approx(200, abs=1)
    assert detections[0].y1 == pytest.approx(120, abs=1)
    assert detections[0].x2 == pytest.approx(600, abs=1)
    assert detections[0].y2 == pytest.approx(520, abs=1)


def test_decode_empty_output():
    assert (
        decode_predictions(
            np.zeros((1, 5, 0), dtype=np.float32),
            confidence=0.5,
            iou_threshold=0.5,
            num_classes=1,
            input_size=(640, 640),
            ratio=1.0,
            pad=(0, 0),
            original_shape=(480, 640),
        )
        == []
    )


def test_demo_model_runs_end_to_end(tmp_path):
    pytest.importorskip("onnx")
    from visionstudio.inference.demo import write_demo_model

    model_path = write_demo_model(tmp_path / "demo.onnx")
    detector = OnnxDetector(model_path)
    detector.warmup()
    assert detector.class_names[:2] == ["demo", "object"]

    frame = np.full((720, 1280, 3), 127, dtype=np.uint8)
    detections = detector.detect(frame, confidence=0.5, iou_threshold=0.5)
    assert detections
    assert all(isinstance(d, Detection) for d in detections)
    assert all(0 <= d.label_id < len(detector.class_names) for d in detections)
    assert all(d.confidence >= 0.5 for d in detections)
    # Boxes must be inside the original frame.
    for detection in detections:
        assert 0 <= detection.x1 < detection.x2 <= 1280
        assert 0 <= detection.y1 < detection.y2 <= 720
        assert detection.width > 1 and detection.height > 1
    assert detector.last_latency_ms > 0


def test_missing_model_raises_clear_error(tmp_path):
    with pytest.raises(ModelError, match="not found"):
        OnnxDetector(tmp_path / "missing.onnx")


def test_wrong_extension_rejected(tmp_path):
    path = tmp_path / "model.pt"
    path.write_bytes(b"x" * 4096)
    with pytest.raises(ModelError, match="onnx"):
        OnnxDetector(path)


def test_corrupt_model_rejected(tmp_path):
    path = tmp_path / "broken.onnx"
    path.write_bytes(b"not-an-onnx" * 200)
    with pytest.raises(ModelError):
        OnnxDetector(path)
