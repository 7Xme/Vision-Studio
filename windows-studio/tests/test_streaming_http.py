"""End-to-end MJPEG over a real local HTTP server."""

from __future__ import annotations

import io
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

from visionstudio.streaming.sources import MjpegSource


def jpeg(color=(30, 90, 150), size=(48, 32)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG")
    return buffer.getvalue()


FRAMES = [jpeg((20 + i * 30, 60, 120)) for i in range(4)]


class MjpegHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        if self.path != "/stream":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for frame in FRAMES:
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                self.wfile.write(b"Content-Length: %d\r\n\r\n" % len(frame))
                self.wfile.write(frame)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
                time.sleep(0.02)
            self.wfile.write(b"--frame--\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        self.close_connection = True

    def log_message(self, *args) -> None:  # silence test output
        pass


def test_mjpeg_source_pulls_frames_from_http_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), MjpegHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    source = MjpegSource(f"http://127.0.0.1:{port}/stream", reconnect=False)
    try:
        source.start()
        deadline = time.time() + 8.0
        packet = None
        while time.time() < deadline and packet is None:
            packet = source.latest()
            if packet is None:
                time.sleep(0.03)

        assert packet is not None, f"no frame received: {source.status().message}"
        assert packet.image.shape == (32, 48, 3)
        assert packet.source == "android"
        status = source.status()
        assert status.connected
        assert status.frames >= 1
        assert status.width == 48 and status.height == 32
    finally:
        source.stop()
        server.shutdown()
        server.server_close()


def test_unreachable_stream_reports_connection_error():
    source = MjpegSource("http://127.0.0.1:9/none", reconnect=False)
    try:
        source.start()
        deadline = time.time() + 6.0
        message = ""
        while time.time() < deadline:
            message = source.status().message
            if "Connection failed" in message or "Stream error" in message:
                break
            time.sleep(0.05)
        assert "Connection failed" in message or "Stream error" in message
        assert source.latest() is None
    finally:
        source.stop()
