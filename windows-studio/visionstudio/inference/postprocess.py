"""Model-agnostic pre/post-processing for YOLO-family ONNX detectors."""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

from ..core.geometry import Detection

log = logging.getLogger(__name__)


def letterbox(
    image: np.ndarray, size: tuple[int, int] = (640, 640), color: int = 114
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize preserving aspect ratio and pad to ``size`` (h, w).

    Returns the padded image, the resize ratio and the ``(pad_x, pad_y)`` offset.
    """
    height, width = image.shape[:2]
    target_h, target_w = size
    if height <= 0 or width <= 0:
        raise ValueError("Empty image passed to letterbox.")
    ratio = min(target_h / height, target_w / width)
    new_w, new_h = int(round(width * ratio)), int(round(height * ratio))
    import cv2

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = target_w - new_w, target_h - new_h
    left, top = int(round(pad_w / 2 - 0.1)), int(round(pad_h / 2 - 0.1))
    right, bottom = pad_w - left, pad_h - top
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(color, color, color)
    )
    return padded, ratio, (left, top)


def scale_boxes(
    boxes: np.ndarray,
    ratio: float,
    pad: tuple[int, int],
    original_shape: tuple[int, int],
) -> np.ndarray:
    """Map letterboxed ``xyxy`` boxes back to original image pixels."""
    boxes = boxes.astype(np.float32).copy()
    boxes[:, [0, 2]] -= pad[0]
    boxes[:, [1, 3]] -= pad[1]
    boxes /= max(ratio, 1e-9)
    height, width = original_shape
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
    return boxes


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    converted = boxes.copy()
    converted[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    converted[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    converted[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    converted[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    return converted


def nms(
    boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, iou_threshold: float
) -> np.ndarray:
    """Class-aware greedy NMS. Returns kept indices."""
    if len(boxes) == 0:
        return np.empty((0,), dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0, inter / union, 0.0)
        different_class = labels[rest] != labels[i]
        # Boxes of other classes must never suppress each other.
        iou = np.where(different_class, 0.0, iou)
        order = rest[iou <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def _as_2d(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2:
        raise ValueError(f"Unsupported model output shape: {array.shape}")
    return array.astype(np.float32)


def _decode_nms_output(
    prediction: np.ndarray,
    *,
    confidence: float,
    input_size: tuple[int, int],
    ratio: float,
    pad: tuple[int, int],
    original_shape: tuple[int, int],
    max_detections: int,
) -> list[Detection]:
    boxes = prediction[:, :4].copy()
    scores = prediction[:, 4]
    labels = prediction[:, 5].astype(np.int32)
    keep = scores >= confidence
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    if len(boxes) == 0:
        return []
    max_coord = float(max(boxes[:, 2].max(), boxes[:, 3].max()))
    original_h, original_w = original_shape
    if max_coord <= 2.0:  # normalized coordinates
        boxes[:, [0, 2]] *= original_w
        boxes[:, [1, 3]] *= original_h
    elif max_coord <= max(input_size) + 2:  # letterboxed coordinate space
        boxes = scale_boxes(boxes, ratio, pad, original_shape)
    else:  # already in original image space
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, original_w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, original_h)
    detections = [
        Detection(int(labels[i]), float(scores[i]), *map(float, boxes[i]))
        for i in range(len(boxes))
        if boxes[i, 2] > boxes[i, 0] and boxes[i, 3] > boxes[i, 1]
    ]
    detections.sort(key=lambda d: d.confidence, reverse=True)
    return detections[:max_detections]


def decode_predictions(
    raw: np.ndarray,
    *,
    confidence: float,
    iou_threshold: float,
    num_classes: int | None,
    input_size: tuple[int, int],
    ratio: float,
    pad: tuple[int, int],
    original_shape: tuple[int, int],
    max_detections: int = 300,
) -> list[Detection]:
    """Decode common Ultralytics/YOLO ONNX output layouts.

    Supported:
    * ``(1, N, 6)``  - already NMS-filtered ``xyxy, score, class``
    * ``(1, 4+nc, N)`` - YOLOv8/YOLO11 raw output (channels first)
    * ``(1, N, 4+nc)`` - transposed export
    * ``(1, 5+nc, N)`` - YOLOv5 raw output with objectness
    """
    prediction = _as_2d(raw)
    if prediction.size == 0:
        return []

    rows, cols = prediction.shape

    # Distinguish NMS-included (N, 6) exports from raw anchors-first outputs
    # that happen to have 6 channels (1-2 class models).  NMS exports cap rows
    # at max_det (usually 300); raw YOLO outputs have thousands of anchors.
    if cols == 6:
        raw_six_channel = num_classes is not None and cols in (4 + num_classes, 5 + num_classes)
        if not raw_six_channel or rows <= 300:
            return _decode_nms_output(
                prediction,
                confidence=confidence,
                input_size=input_size,
                ratio=ratio,
                pad=pad,
                original_shape=original_shape,
                max_detections=max_detections,
            )

    # Orient raw output as (anchors, channels).  Prefer the dimension that
    # matches the expected channel count (4+nc or 5+nc); otherwise assume the
    # smaller dimension is channels.
    transpose = rows <= 100 and rows < cols
    if num_classes is not None:
        expected = {4 + num_classes, 5 + num_classes}
        rows_is_channels = rows in expected and cols not in expected
        cols_is_channels = cols in expected and rows not in expected
        if rows_is_channels:
            transpose = True
        elif cols_is_channels:
            transpose = False
        elif rows in expected and cols in expected:
            transpose = rows <= cols
    elif rows <= 100 and cols < 8:
        transpose = True
    if transpose:
        prediction = prediction.T
        rows, cols = prediction.shape

    if num_classes is not None and cols == 5 + num_classes:
        has_objectness = True
        class_count = num_classes
    elif num_classes is not None and cols == 4 + num_classes:
        has_objectness = False
        class_count = num_classes
    else:
        # Trust the tensor layout over the project's class list: a mismatch
        # usually means the model was exported with different classes.
        has_objectness = False
        class_count = max(1, cols - 4)
        if num_classes is not None and cols - 4 != num_classes:
            log.warning(
                "Model has %d classes but project defines %d; using model classes.",
                class_count,
                num_classes,
            )

    class_start = 5 if has_objectness else 4
    class_scores = prediction[:, class_start : class_start + class_count]
    if class_scores.shape[1] == 0:
        return []

    labels = class_scores.argmax(axis=1)
    best = class_scores[np.arange(len(labels)), labels]
    if has_objectness:
        best = best * prediction[:, 4]
    keep = best >= confidence
    if not np.any(keep):
        return []

    boxes = xywh_to_xyxy(prediction[keep, :4])
    scores = best[keep].astype(np.float32)
    labels = labels[keep].astype(np.int32)
    boxes = scale_boxes(boxes, ratio, pad, original_shape)

    kept = nms(boxes, scores, labels, iou_threshold)[:max_detections]
    detections = [
        Detection(int(labels[i]), float(scores[i]), *map(float, boxes[i])) for i in kept
    ]
    return [d for d in detections if d.width > 1 and d.height > 1]


def combine_outputs(outputs: Sequence[np.ndarray]) -> np.ndarray:
    """Merge split ``(boxes, scores)`` exports into one ``(N, 4+nc)`` array."""
    arrays = [_as_2d(np.asarray(o)) for o in outputs if np.asarray(o).size]
    if not arrays:
        raise ValueError("Model produced no output tensors.")
    if len(arrays) == 1:
        return arrays[0]
    boxes = next((a for a in arrays if a.shape[0] == 4), None)
    scores = next((a for a in arrays if a is not boxes), None)
    if boxes is None or scores is None or boxes.shape[1] != scores.shape[0]:
        return arrays[0]
    return np.concatenate([boxes.T, scores], axis=1)
