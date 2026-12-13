"""Reconnecting MJPEG-over-HTTP reader.

Works with the bundled Android streamer (multipart/x-mixed-replace) and most
IP cameras.  It deliberately avoids OpenCV's ``VideoCapture`` so that stream
errors are visible and reconnects are controllable.
"""

from __future__ import annotations

import logging
import threading

import requests

log = logging.getLogger(__name__)

JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"
MAX_BUFFER = 8 * 1024 * 1024


class MjpegStreamReader:
    """Background reader that exposes the newest JPEG frame."""

    def __init__(
        self,
        url: str,
        timeout: tuple[float, float] = (5.0, 20.0),
        reconnect: bool = True,
    ) -> None:
        self.url = url
        self.timeout = timeout
        self.reconnect = reconnect
        self._lock = threading.Lock()
        self._frame: bytes | None = None
        self._sequence = 0
        self._last_error: str | None = None
        self._running = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._response: requests.Response | None = None
        self._frames = 0

    # ------------------------------------------------------------------ API
    def start(self) -> None:
        if self.is_running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="mjpeg-reader", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        response = self._response
        if response is not None:
            try:
                response.close()
            except Exception:  # noqa: BLE001 - closing a dead socket is best effort
                pass
        thread = self._thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        self._thread = None

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    @property
    def frame_sequence(self) -> int:
        with self._lock:
            return self._sequence

    @property
    def frames_received(self) -> int:
        with self._lock:
            return self._frames

    def latest_jpeg(self) -> bytes | None:
        with self._lock:
            return self._frame

    # ------------------------------------------------------------- internals
    def _set_error(self, message: str) -> None:
        with self._lock:
            self._last_error = message
        log.warning("MJPEG %s: %s", self.url, message)

    def _store(self, jpeg: bytes) -> None:
        with self._lock:
            self._frame = jpeg
            self._sequence += 1
            self._frames += 1
            self._last_error = None

    def _run(self) -> None:
        self._running = True
        backoff = 1.0
        last_count = self._frames
        while not self._stop.is_set():
            try:
                response = requests.get(
                    self.url,
                    stream=True,
                    timeout=self.timeout,
                    headers={"User-Agent": "VisionStudio/1.0", "Accept": "multipart/x-mixed-replace, */*"},
                )
                if response.status_code != 200:
                    self._set_error(f"HTTP {response.status_code} from stream")
                    response.close()
                    raise RuntimeError("bad status")
                self._response = response
                response.raw.decode_content = False
                self._consume(response)
                if not self._stop.is_set():
                    self._set_error("Stream closed by camera")
            except requests.exceptions.RequestException as exc:
                if not self._stop.is_set():
                    self._set_error(f"Connection failed: {exc.__class__.__name__}")
            except Exception as exc:  # noqa: BLE001 - keep the reader alive
                if not self._stop.is_set():
                    self._set_error(f"Stream error: {exc}")
            finally:
                response, self._response = self._response, None
                if response is not None:
                    try:
                        response.close()
                    except Exception:  # noqa: BLE001
                        pass
            if self._stop.is_set():
                break
            if not self.reconnect:
                break
            # Reset backoff once frames are flowing again.
            if self._frames > last_count:
                backoff = 1.0
                last_count = self._frames
            self._stop.wait(backoff)
            backoff = min(backoff * 1.6, 5.0)
        self._running = False

    def _consume(self, response: requests.Response) -> None:
        buffer = b""
        for chunk in response.iter_content(chunk_size=16384):
            if self._stop.is_set():
                return
            if not chunk:
                continue
            buffer += chunk
            while True:
                start = buffer.find(JPEG_SOI)
                if start < 0:
                    # No JPEG started yet: keep only the tail (headers/boundary noise).
                    buffer = buffer[-64:]
                    break
                end = buffer.find(JPEG_EOI, start + 2)
                if end < 0:
                    buffer = buffer[start:]
                    break
                frame = buffer[start : end + 2]
                buffer = buffer[end + 2 :]
                if len(frame) > 128:
                    self._store(frame)
            if len(buffer) > MAX_BUFFER:
                self._set_error("Frame buffer overflow - resetting stream")
                buffer = b""
                return
