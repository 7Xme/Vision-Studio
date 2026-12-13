"""MJPEG parsing and source plumbing."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from visionstudio.streaming.mjpeg import MjpegStreamReader


def jpeg(color=(10, 20, 30), size=(32, 24)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG")
    return buffer.getvalue()


class FakeResponse:
    def __init__(self, chunks):
        self.chunks = chunks

    def iter_content(self, chunk_size: int = 16384):
        for chunk in self.chunks:
            yield chunk


def test_parser_extracts_frames_across_chunk_boundaries():
    first, second = jpeg((255, 0, 0)), jpeg((0, 255, 0))
    boundary = b"\r\n--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
    body = boundary % len(first) + first + boundary % len(second) + second + b"\r\n--frame--\r\n"
    chunks = [body[i : i + 71] for i in range(0, len(body), 71)]
    reader = MjpegStreamReader("http://example/stream")
    reader._consume(FakeResponse(chunks))
    assert reader.frames_received == 2
    assert reader.latest_jpeg() == second
    assert reader.frame_sequence == 2
    assert reader.last_error is None


def test_parser_ignores_noise_before_jpeg():
    frame = jpeg()
    body = b"garbage" + frame + b"\r\n--frame\r\n"
    reader = MjpegStreamReader("http://example/stream")
    reader._consume(FakeResponse([body]))
    assert reader.frames_received == 1
    assert reader.latest_jpeg() == frame


def test_reader_starts_idle_and_can_stop_cleanly():
    reader = MjpegStreamReader("http://127.0.0.1:9/none")
    assert reader.latest_jpeg() is None
    assert reader.is_running is False
    reader.stop()  # safe without start


def test_publish_requires_ndarray():
    from visionstudio.streaming.sources import FrameSource

    class Source(FrameSource):
        kind = "fake"

        def start(self):
            pass

    source = Source()
    source._publish(np.zeros((16, 24, 3), dtype=np.uint8), "Live")
    packet = source.latest()
    assert packet is not None
    assert packet.image.shape == (16, 24, 3)
    status = source.status()
    assert status.connected and status.frames == 1
    assert status.width == 24 and status.height == 16
