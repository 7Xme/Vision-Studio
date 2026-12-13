"""TTS narration package."""

from .narrator import (
    NarrationEngine,
    NarrationSettings,
    NullSpeaker,
    PiperSpeaker,
    Pyttsx3Speaker,
    Speaker,
    create_speaker,
)

__all__ = [
    "NarrationEngine",
    "NarrationSettings",
    "NullSpeaker",
    "PiperSpeaker",
    "Pyttsx3Speaker",
    "Speaker",
    "create_speaker",
]
