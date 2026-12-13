"""ONNX Runtime detector with YOLO-family decoding."""

from __future__ import annotations

import ast
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ..core.geometry import Detection
from .postprocess import combine_outputs, decode_predictions, letterbox

log = logging.getLogger(__name__)

GENERIC_CLASSES = ["object"]


class ModelError(RuntimeError):
    """A model file is missing, unreadable or incompatible."""


@dataclass
class ModelInfo:
    path: Path
    classes: list[str]
    input_size: tuple[int, int]
    outputs: int
    providers: list[str]


def _parse_names(metadata: dict[str, str]) -> list[str] | None:
    for key in ("names", "classes", "labels"):
        raw = metadata.get(key)
        if not raw:
            continue
        try:
            parsed = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            continue
        if isinstance(parsed, dict):
            try:
                return [str(parsed[i]) for i in sorted(parsed)]
            except KeyError:
                return [str(v) for _, v in sorted(parsed.items())]
        if isinstance(parsed, (list, tuple)):
            return [str(v) for v in parsed]
    return None


class OnnxDetector:
    """Thin wrapper around an ONNX detection model."""

    def __init__(
        self,
        model_path: str | Path,
        class_names: Sequence[str] | None = None,
        providers: Sequence[str] | None = None,
    ) -> None:
        path = Path(model_path)
        if not path.exists():
            raise ModelError(f"Model file not found: {path}")
        if path.suffix.lower() != ".onnx":
            raise ModelError(f"Expected an .onnx model, got: {path.name}")
        if path.stat().st_size < 256:
            raise ModelError(f"Model file looks corrupt (too small): {path.name}")

        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - dependency is required
            raise ModelError("onnxruntime is not installed. Run: pip install onnxruntime") from exc

        available = set(ort.get_available_providers())
        requested = list(providers) if providers else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.providers = [p for p in requested if p in available] or ["CPUExecutionProvider"]

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        try:
            self.session = ort.InferenceSession(str(path), sess_options=options, providers=self.providers)
        except Exception as exc:  # noqa: BLE001 - surface ORT errors verbatim
            raise ModelError(f"Cannot load {path.name}: {exc}") from exc

        inputs = self.session.get_inputs()
        if not inputs:
            raise ModelError("Model has no inputs.")
        self.input_name = inputs[0].name
        shape = list(inputs[0].shape)
        height = shape[2] if len(shape) >= 4 and isinstance(shape[2], int) and shape[2] > 0 else 640
        width = shape[3] if len(shape) >= 4 and isinstance(shape[3], int) and shape[3] > 0 else 640
        self.input_size = (int(height), int(width))
        self.output_names = [o.name for o in self.session.get_outputs()]

        metadata = {}
        try:
            metadata = dict(self.session.get_modelmeta().custom_metadata_map or {})
        except Exception:  # noqa: BLE001 - metadata is optional
            pass
        model_names = _parse_names(metadata)
        if model_names:
            # The exported model's own names describe its output channels, so
            # they take precedence over the project list for decoding.
            self.class_names = list(model_names)
            if class_names and len(class_names) != len(model_names):
                log.warning(
                    "Project classes (%d) differ from model metadata (%d). Labels may be misnamed.",
                    len(class_names),
                    len(model_names),
                )
        elif class_names:
            self.class_names = list(class_names)
        else:
            self.class_names = list(GENERIC_CLASSES)
        self.path = path
        self.last_latency_ms = 0.0

    # ------------------------------------------------------------------ info
    @property
    def info(self) -> ModelInfo:
        return ModelInfo(
            path=self.path,
            classes=list(self.class_names),
            input_size=self.input_size,
            outputs=len(self.output_names),
            providers=list(self.providers),
        )

    def warmup(self) -> None:
        height, width = self.input_size
        dummy = np.zeros((1, 3, height, width), dtype=np.float32)
        try:
            self.session.run(self.output_names, {self.input_name: dummy})
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"Model warm-up failed: {exc}") from exc

    # -------------------------------------------------------------- inference
    def detect(
        self,
        frame: np.ndarray,
        confidence: float = 0.35,
        iou_threshold: float = 0.45,
        max_detections: int = 300,
    ) -> list[Detection]:
        if frame is None or getattr(frame, "size", 0) == 0:
            return []
        original_h, original_w = frame.shape[:2]
        padded, ratio, pad = letterbox(frame, self.input_size)
        blob = padded[:, :, ::-1].transpose(2, 0, 1)[np.newaxis]
        blob = np.ascontiguousarray(blob, dtype=np.float32) / 255.0

        started = time.perf_counter()
        try:
            outputs = self.session.run(self.output_names, {self.input_name: blob})
        except Exception as exc:  # noqa: BLE001 - inference must not crash the UI
            raise ModelError(f"Inference failed: {exc}") from exc
        self.last_latency_ms = (time.perf_counter() - started) * 1000.0

        raw = combine_outputs(outputs) if len(outputs) > 1 else outputs[0]
        known_names = len(self.class_names) if self.class_names != GENERIC_CLASSES else None
        return decode_predictions(
            raw,
            confidence=float(confidence),
            iou_threshold=float(iou_threshold),
            num_classes=known_names,
            input_size=self.input_size,
            ratio=ratio,
            pad=pad,
            original_shape=(original_h, original_w),
            max_detections=max_detections,
        )

    def class_name(self, label_id: int) -> str:
        if 0 <= label_id < len(self.class_names):
            return self.class_names[label_id]
        return f"class {label_id}"


def validate_model(path: str | Path) -> ModelInfo:
    """Load a model just to verify it; raises :class:`ModelError`."""
    detector = OnnxDetector(path)
    return detector.info
