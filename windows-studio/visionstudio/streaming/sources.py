"""Network frame sources and local capture sources.

Every source runs a background thread that keeps only the newest frame, so the
UI never blocks on the network and slow consumers cannot build a backlog.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .mjpeg import MjpegStreamReader

log = logging.getLogger(__name__)

SUPPORTED_LOCAL_IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class FramePacket:
    image: object  # numpy uint8 BGR array
    timestamp: float
    sequence: int
    source: str


@dataclass
class SourceStatus:
    connected: bool = False
    message: str = "Idle"
    fps: float = 0.0
    width: int = 0
    height: int = 0
    frames: int = 0


class FrameSource:
    """Base class: pull the latest packet from a worker thread."""

    kind = "source"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: FramePacket | None = None
        self._status = SourceStatus()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sequence = 0
        self._frame_times: list[float] = []

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        self._thread = None
        self._set_status(connected=False, message="Stopped")

    @property
    def is_running(self) -> bool:
        thread = self._thread
        return bool(thread and thread.is_alive() and not self._stop.is_set())

    # -- consumer API ------------------------------------------------------
    def latest(self) -> FramePacket | None:
        with self._lock:
            return self._latest

    def status(self) -> SourceStatus:
        with self._lock:
            return SourceStatus(**self._status.__dict__)

    # -- producer helpers --------------------------------------------------
    def _publish(self, image, message: str | None = None) -> None:
        now = time.monotonic()
        self._sequence += 1
        height, width = image.shape[:2]
        with self._lock:
            self._latest = FramePacket(image=image, timestamp=now, sequence=self._sequence, source=self.kind)
            self._frame_times.append(now)
            self._frame_times = [t for t in self._frame_times if now - t <= 2.0]
            fps = len(self._frame_times) / 2.0
            self._status.connected = True
            self._status.message = message or "Live"
            self._status.fps = round(fps, 1)
            self._status.width = width
            self._status.height = height
            self._status.frames += 1

    def _set_status(self, **changes) -> None:
        with self._lock:
            for key, value in changes.items():
                setattr(self._status, key, value)

    def _raise_status(self, message: str) -> None:
        self._set_status(connected=False, message=message, fps=0.0)
        log.warning("[%s] %s", self.kind, message)


class MjpegSource(FrameSource):
    """Android streamer / any MJPEG-over-HTTP URL."""

    kind = "android"

    def __init__(self, url: str, reconnect: bool = True) -> None:
        super().__init__()
        self.url = url
        self.reconnect = reconnect
        self._reader = MjpegStreamReader(url)
        self._last_frame: bytes | None = None
        self._last_sequence = -1

    def start(self) -> None:
        if self.is_running:
            return
        self._stop.clear()
        self._reader = MjpegStreamReader(self.url, reconnect=self.reconnect)
        self._last_frame = None
        self._last_sequence = -1
        self._reader.start()
        self._thread = threading.Thread(target=self._pump, name="mjpeg-source", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._reader.stop()
        super().stop()

    def _pump(self) -> None:
        import cv2
        import numpy as np

        stalled = 0.0
        while not self._stop.is_set():
            sequence = self._reader.frame_sequence
            if sequence == self._last_sequence:
                stalled += 0.05
                error = self._reader.last_error
                if error:
                    self._raise_status(error)
                elif stalled > 10.0:
                    self._raise_status("No frames received (stream stalled)")
                    stalled = 0.0
                self._stop.wait(0.05)
                continue
            stalled = 0.0
            frame = self._reader.latest_jpeg()
            if frame is None:
                self._last_sequence = sequence
                error = self._reader.last_error
                if error:
                    self._raise_status(error)
                self._stop.wait(0.02)
                continue
            self._last_sequence = sequence
            self._last_frame = frame
            try:
                image = cv2.imdecode(np.frombuffer(frame, dtype=np.uint8), cv2.IMREAD_COLOR)
            except cv2.error:
                image = None
            if image is None:
                self._raise_status("Received an undecodable frame")
                continue
            self._publish(image, message="Live (Android)")
            self._stop.wait(0.001)


class WebcamSource(FrameSource):
    """Local USB / built-in camera via OpenCV."""

    kind = "webcam"

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720) -> None:
        super().__init__()
        self.index = index
        self.width = width
        self.height = height
        self._capture = None

    def start(self) -> None:
        if self.is_running:
            return
        import cv2

        self._stop.clear()
        capture = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if not capture.isOpened():
            capture.release()
            capture = cv2.VideoCapture(self.index)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(
                f"Cannot open webcam {self.index}. Close other apps using it or pick another index."
            )
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._capture = capture
        self._thread = threading.Thread(target=self._pump, name="webcam-source", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        capture, self._capture = self._capture, None
        if capture is not None:
            capture.release()
        super().stop()

    def _pump(self) -> None:
        import cv2

        failures = 0
        while not self._stop.is_set():
            capture = self._capture
            if capture is None:
                break
            ok, frame = capture.read()
            if not ok or frame is None:
                failures += 1
                self._raise_status("Webcam frame dropped")
                if failures > 30:
                    self._raise_status("Webcam stopped delivering frames")
                    break
                time.sleep(0.05)
                continue
            failures = 0
            self._publish(frame, message="Live (webcam)")
        del cv2


class FolderSource(FrameSource):
    """Replay a folder of images (useful for demos without hardware)."""

    kind = "folder"

    def __init__(self, folder: str | Path, fps: float = 4.0, loop: bool = True) -> None:
        super().__init__()
        self.folder = Path(folder)
        self.fps = max(0.2, float(fps))
        self.loop = loop
        self._images: list[Path] = []

    def _scan(self) -> list[Path]:
        if not self.folder.is_dir():
            raise RuntimeError(f"Image folder not found: {self.folder}")
        images = sorted(
            p for p in self.folder.iterdir() if p.suffix.lower() in SUPPORTED_LOCAL_IMAGES
        )
        if not images:
            raise RuntimeError(f"No images in {self.folder}")
        return images

    def start(self) -> None:
        if self.is_running:
            return
        self._images = self._scan()
        self._stop.clear()
        self._thread = threading.Thread(target=self._pump, name="folder-source", daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        import cv2

        delay = 1.0 / self.fps
        index = 0
        total = len(self._images)
        while not self._stop.is_set():
            path = self._images[index]
            image = cv2.imread(str(path))
            if image is None:
                log.warning("Skipping unreadable image %s", path)
            else:
                self._publish(image, message=f"Replay {index + 1}/{total}: {path.name}")
            index += 1
            if index >= total:
                if not self.loop:
                    self._set_status(connected=False, message="Replay finished")
                    return
                index = 0
            self._stop.wait(delay)


def iter_images(folder: str | Path) -> Iterator[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        return iter(())
    return iter(sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED_LOCAL_IMAGES))
