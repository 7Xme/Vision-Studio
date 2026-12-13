"""Text-to-speech narration with cooldown / debounce.

The engine is Qt-free: it is driven by the inference worker and delegated to a
background speaker thread, so speech never blocks video processing.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

from ..core.geometry import Detection
from ..core.scene import describe_scene

log = logging.getLogger(__name__)


class Speaker(Protocol):
    def speak(self, text: str) -> None: ...
    def stop(self) -> None: ...
    def shutdown(self) -> None: ...


class NullSpeaker:
    """Used when pyttsx3 is unavailable; records text for the UI log."""

    def __init__(self) -> None:
        self.last_text = ""

    def speak(self, text: str) -> None:
        self.last_text = text

    def stop(self) -> None:
        pass

    def shutdown(self) -> None:
        pass


class Pyttsx3Speaker:
    """Serialised pyttsx3 playback on a dedicated thread."""

    def __init__(self, rate: int = 175, volume: float = 1.0) -> None:
        self.rate = rate
        self.volume = volume
        self.error: str | None = None
        self._queue: queue.Queue[str | None] = queue.Queue(maxsize=8)
        self._thread: threading.Thread | None = None
        self._engine = None
        self._lock = threading.Lock()

    @property
    def is_available(self) -> bool:
        return self.error is None

    def _ensure_thread(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            # Clear a previous init failure so we can retry (e.g. transient COM issue).
            self.error = None
            self._thread = threading.Thread(target=self._run, name="tts-speaker", daemon=True)
            self._thread.start()

    def speak(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        self._ensure_thread()
        try:
            self._queue.put_nowait(text)
        except queue.Full:
            log.debug("TTS queue full; dropping utterance")

    def stop(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        engine = self._engine
        if engine is not None:
            try:
                engine.stop()
            except Exception:  # noqa: BLE001 - stopping a busy engine is best effort
                pass

    def shutdown(self) -> None:
        self.stop()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=2.0)

    def _run(self) -> None:
        co_initialized = False
        try:
            # SAPI5 (Windows default) uses COM and must be initialized on this thread.
            try:
                import pythoncom  # type: ignore[import-not-found]

                pythoncom.CoInitialize()
                co_initialized = True
            except Exception:
                pass

            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
            engine.setProperty("volume", self.volume)
            self._engine = engine
        except Exception as exc:  # noqa: BLE001 - voices may be missing on the machine
            self.error = f"TTS unavailable: {exc}"
            log.warning(self.error)
            if co_initialized:
                try:
                    import pythoncom  # type: ignore[import-not-found]

                    pythoncom.CoUninitialize()
                except Exception:
                    pass
            return

        try:
            while True:
                try:
                    text = self._queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                if text is None:
                    break
                try:
                    self._engine.say(text)
                    self._engine.runAndWait()
                except Exception as exc:  # noqa: BLE001
                    self.error = f"Speech failed: {exc}"
                    log.warning("Speech failed: %s", exc)
        finally:
            try:
                self._engine.stop()
            except Exception:  # noqa: BLE001
                pass
            self._engine = None
            if co_initialized:
                try:
                    import pythoncom  # type: ignore[import-not-found]

                    pythoncom.CoUninitialize()
                except Exception:
                    pass


@dataclass
class NarrationSettings:
    enabled: bool = True
    cooldown: float = 4.0          # seconds before the same label is announced again
    min_interval: float = 2.5      # minimum gap between any two utterances
    mode: str = "scene"            # "scene" or "labels"


class NarrationEngine:
    """Turns detections into occasional spoken sentences.

    * ``scene``  - "I see 2 persons and a cup." (only when a label is fresh)
    * ``labels`` - "person, cup" for labels past their cooldown
    """

    def __init__(
        self,
        speaker: Speaker | None = None,
        settings: NarrationSettings | None = None,
        clock: Callable[[], float] = time.monotonic,
        on_spoken: Callable[[str], None] | None = None,
    ) -> None:
        self.speaker: Speaker = speaker or NullSpeaker()
        self.settings = settings or NarrationSettings()
        self._clock = clock
        self._on_spoken = on_spoken
        self._last_spoken: dict[str, float] = {}
        self._last_any: float = -1e9
        self._last_text = ""

    # ------------------------------------------------------------- controls
    def set_enabled(self, enabled: bool) -> None:
        self.settings.enabled = enabled
        if not enabled:
            self.speaker.stop()

    @property
    def enabled(self) -> bool:
        return self.settings.enabled

    def reset(self) -> None:
        self._last_spoken.clear()
        self._last_any = -1e9
        self._last_text = ""
        self.speaker.stop()

    def shutdown(self) -> None:
        self.speaker.stop()
        self.speaker.shutdown()

    # ------------------------------------------------------------- narration
    def consider(
        self, detections: Sequence[Detection], class_names: Sequence[str]
    ) -> str | None:
        """Call per inference result. Returns the spoken text, if any."""
        if not self.settings.enabled:
            return None
        now = self._clock()
        if now - self._last_any < self.settings.min_interval:
            return None

        names = [
            class_names[d.label_id] if 0 <= d.label_id < len(class_names) else "object"
            for d in detections
        ]
        fresh: list[str] = []
        seen: set[str] = set()
        for name in names:
            if name in seen:
                continue
            seen.add(name)
            last = self._last_spoken.get(name)
            if last is None or now - last >= self.settings.cooldown:
                fresh.append(name)

        if not fresh:
            return None

        if self.settings.mode == "labels":
            text = ", ".join(fresh[:3])
        else:
            text = describe_scene(list(detections), list(class_names))
        if not text or text == self._last_text:
            # Identical consecutive sentences add nothing; wait for a change.
            if text == self._last_text and text:
                return None
        if not text:
            return None

        self._last_any = now
        for name in fresh:
            self._last_spoken[name] = now
        self._last_text = text
        self.speaker.speak(text)
        if self._on_spoken:
            self._on_spoken(text)
        return text
