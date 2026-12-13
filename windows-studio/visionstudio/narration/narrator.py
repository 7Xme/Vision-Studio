"""Text-to-speech narration with cooldown / debounce.

The engine is Qt-free: it is driven by the inference worker and delegated to a
background speaker thread, so speech never blocks video processing.
"""

from __future__ import annotations

import io
import logging
import queue
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol, Sequence

from ..core.geometry import Detection
from ..core.scene import describe_scene

log = logging.getLogger(__name__)


class Speaker(Protocol):
    def speak(self, text: str) -> None: ...
    def stop(self) -> None: ...
    def shutdown(self) -> None: ...


class NullSpeaker:
    """Used when no TTS backend is available; records text for the UI log."""

    def __init__(self) -> None:
        self.last_text = ""
        self.error: str | None = None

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


class PiperSpeaker:
    """Local neural TTS using a Piper ONNX voice model.

    Requires the ``piper-tts`` package and a voice model (.onnx + .onnx.json).
    Playback uses the Windows stdlib ``winsound`` module, so no extra audio
    dependency is needed.
    """

    def __init__(self, model_path: str = "") -> None:
        self.model_path = str(model_path or "").strip()
        self.error: str | None = None
        self._queue: queue.Queue[str | None] = queue.Queue(maxsize=8)
        self._thread: threading.Thread | None = None
        self._voice = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()

    @property
    def is_available(self) -> bool:
        return self.error is None

    def _ensure_thread(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self.error = None
            self._thread = threading.Thread(target=self._run, name="piper-tts-speaker", daemon=True)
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
        self._stop_event.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        # Interrupt current winsound playback if any.
        try:
            import winsound

            winsound.PlaySound(None, winsound.SND_PURGE)
        except Exception:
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

    def _load_voice(self):
        if not self.model_path:
            raise RuntimeError(
                "No Piper voice model selected. Download a voice or choose a .onnx model file."
            )
        model = Path(self.model_path)
        if not model.exists():
            raise RuntimeError(f"Piper voice model not found: {model}")
        try:
            from piper import PiperVoice  # type: ignore[import-not-found]
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "Piper TTS is not installed. Install it with: pip install piper-tts"
            ) from exc

        config_path = model.with_name(model.name + ".json")
        if not config_path.exists():
            # Also accept the older "<name>.json" next to "<name>.onnx"
            alt = model.with_suffix(".json")
            config_path = alt if alt.exists() else config_path
        try:
            if config_path.exists():
                return PiperVoice.load(str(model), config_path=str(config_path))
            return PiperVoice.load(str(model))
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Could not load Piper voice model: {exc}") from exc

    def _synthesize_wav(self, text: str) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            # piper-tts >= 1.2 uses synthesize_wav(text, wav_file)
            synth = getattr(self._voice, "synthesize_wav", None)
            if synth is not None:
                synth(text, wav_file)
            else:
                # Older piper API: synthesize(text, wav_file)
                self._voice.synthesize(text, wav_file)
        return buf.getvalue()

    def _run(self) -> None:
        try:
            self._voice = self._load_voice()
        except Exception as exc:  # noqa: BLE001
            self.error = str(exc)
            log.warning("Piper TTS unavailable: %s", exc)
            return

        try:
            import winsound
        except Exception as exc:  # noqa: BLE001
            self.error = f"winsound is unavailable: {exc}"
            log.warning(self.error)
            return

        while True:
            try:
                text = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if text is None:
                break
            if self._stop_event.is_set():
                self._stop_event.clear()
                continue
            try:
                wav_bytes = self._synthesize_wav(text)
                if self._stop_event.is_set():
                    self._stop_event.clear()
                    continue
                # SND_MEMORY plays from bytes; SND_SYNC keeps it on this thread.
                winsound.PlaySound(wav_bytes, winsound.SND_MEMORY | winsound.SND_NODEFAULT)
            except Exception as exc:  # noqa: BLE001
                self.error = f"Piper speech failed: {exc}"
                log.warning("Piper speech failed: %s", exc)
            finally:
                self._stop_event.clear()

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


def create_speaker(
    engine: str = "auto",
    piper_model_path: str = "",
) -> tuple[Speaker, str, str]:
    """Create a TTS speaker.

    Returns ``(speaker, resolved_engine, message)`` where *resolved_engine* is the
    engine actually selected (``piper``, ``windows``, or ``none``) and *message* is
    a human-readable status hint for the UI.
    """
    choice = (engine or "auto").strip().lower()

    def _piper_ready() -> bool:
        model = Path(str(piper_model_path or "").strip())
        if not model.exists():
            return False
        try:
            import importlib.util

            return importlib.util.find_spec("piper") is not None
        except Exception:
            return False

    def _windows_available() -> bool:
        try:
            import importlib.util

            return importlib.util.find_spec("pyttsx3") is not None
        except Exception:
            return False

    if choice == "piper":
        model = Path(str(piper_model_path or "").strip())
        if not str(piper_model_path or "").strip():
            speaker: Speaker = PiperSpeaker(model_path=piper_model_path)
            speaker.error = "Piper selected but no voice model is set. Click 'Download small English voice' or browse to a .onnx model."
            return (speaker, "piper", speaker.error)
        if not model.exists():
            speaker = PiperSpeaker(model_path=piper_model_path)
            speaker.error = f"Piper model not found: {model}"
            return (speaker, "piper", speaker.error)
        speaker = PiperSpeaker(model_path=piper_model_path)
        return speaker, "piper", "Local Piper voice model. Speech is queued off the video thread."

    if choice == "windows":
        if _windows_available():
            return Pyttsx3Speaker(), "windows", "Windows SAPI voice. Speech is queued off the video thread."
        speaker = NullSpeaker()
        speaker.error = "pyttsx3 is not installed."
        return speaker, "none", "pyttsx3 is not installed - narration disabled."

    # auto: prefer Piper when a model is configured, then Windows SAPI.
    model = Path(str(piper_model_path or "").strip())
    if model.exists():
        # Model is configured; use Piper even if package/import fails so the
        # error message tells the user exactly what to install.
        return PiperSpeaker(model_path=piper_model_path), "piper", "Local Piper voice model. Speech is queued off the video thread."
    if _piper_ready():
        return PiperSpeaker(model_path=piper_model_path), "piper", "Local Piper voice model. Speech is queued off the video thread."
    if _windows_available():
        return (
            Pyttsx3Speaker(),
            "windows",
            "Windows SAPI voice (pyttsx3). If this does not work on your PC, switch Engine to 'Piper local model' and download a voice.",
        )
    speaker = NullSpeaker()
    speaker.error = "No TTS engine available."
    return (
        speaker,
        "none",
        "No local TTS available. Select a Piper voice model (recommended) or install pyttsx3.",
    )
