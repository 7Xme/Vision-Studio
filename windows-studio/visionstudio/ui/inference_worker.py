"""Background inference worker (Qt thread)."""

from __future__ import annotations

import time

from PySide6.QtCore import QThread, Signal

from ..inference.detector import ModelError, OnnxDetector
from ..narration.narrator import NarrationEngine
from ..streaming.sources import FrameSource


class InferenceWorker(QThread):
    resultReady = Signal(object, object)   # FramePacket, list[Detection]
    statsReady = Signal(float, float)      # measured fps, latency ms
    error = Signal(str)
    spoken = Signal(str)
    startedProcessing = Signal()

    def __init__(
        self,
        source: FrameSource,
        detector: OnnxDetector,
        narration: NarrationEngine,
        confidence: float,
        iou_threshold: float,
        target_fps: float,
    ) -> None:
        super().__init__()
        self.source = source
        self.detector = detector
        self.narration = narration
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.target_fps = max(0.5, target_fps)
        self._running = True
        self.class_names = list(detector.class_names)

    def stop(self) -> None:
        self._running = False

    def set_target_fps(self, fps: float) -> None:
        """Let the UI change the rate while the worker is already running."""
        self.target_fps = max(0.5, float(fps))

    def run(self) -> None:  # noqa: D401 - QThread entry point
        self.startedProcessing.emit()
        last_sequence = -1
        next_deadline = 0.0
        frame_times: list[float] = []
        failure: str | None = None

        while self._running:
            packet = self.source.latest()
            if packet is None:
                self.msleep(20)
                continue
            if packet.sequence == last_sequence:
                self.msleep(10)
                continue
            now = time.perf_counter()
            if now < next_deadline:
                self.msleep(max(1, int((next_deadline - now) * 1000)))
                continue
            last_sequence = packet.sequence
            next_deadline = max(now, next_deadline) + (1.0 / self.target_fps)
            try:
                detections = self.detector.detect(
                    packet.image, self.confidence, self.iou_threshold
                )
            except ModelError as exc:
                failure = str(exc)
                break
            except Exception as exc:  # noqa: BLE001 - never kill the UI silently
                failure = f"Unexpected inference error: {exc}"
                break

            frame_times.append(now)
            frame_times = [t for t in frame_times if now - t <= 2.0]
            fps = len(frame_times) / 2.0
            self.resultReady.emit(packet, detections)
            self.statsReady.emit(fps, self.detector.last_latency_ms)

            if detections:
                text = self.narration.consider(detections, self.class_names)
                if text:
                    self.spoken.emit(text)

        if failure:
            self.error.emit(failure)
