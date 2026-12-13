"""TTS narration package."""

from .narrator import (
    NarrationEngine,
    NarrationSettings,
    NullSpeaker,
    Pyttsx3Speaker,
    Speaker,
)

__all__ = [
    "NarrationEngine",
    "NarrationSettings",
    "NullSpeaker",
    "Pyttsx3Speaker",
    "Speaker",
]
