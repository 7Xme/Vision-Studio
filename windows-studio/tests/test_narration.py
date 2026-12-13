"""Narration debounce/cooldown behaviour."""

from __future__ import annotations

from visionstudio.core.geometry import Detection
from visionstudio.narration.narrator import (
    NarrationEngine,
    NarrationSettings,
    NullSpeaker,
)


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class FakeSpeaker:
    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.stopped = 0
        self.shutdown_called = False

    def speak(self, text: str) -> None:
        self.spoken.append(text)

    def stop(self) -> None:
        self.stopped += 1

    def shutdown(self) -> None:
        self.shutdown_called = True


def detection(label: int, confidence: float = 0.9) -> Detection:
    return Detection(label, confidence, 0, 0, 10, 10)


def make_engine(clock: Clock, speaker: FakeSpeaker, **settings):
    defaults = dict(enabled=True, cooldown=5.0, min_interval=2.5, mode="scene")
    defaults.update(settings)
    return NarrationEngine(
        speaker=speaker,
        settings=NarrationSettings(**defaults),
        clock=clock,
    )


def test_speaks_first_scene_then_respects_cooldown():
    clock = Clock()
    speaker = FakeSpeaker()
    engine = make_engine(clock, speaker)
    names = ["person", "cup"]

    assert engine.consider([detection(0)], names) == "I see a person."
    clock.t = 1.0
    assert engine.consider([detection(0)], names) is None  # min interval
    clock.t = 3.0
    assert engine.consider([detection(0)], names) is None  # label cooldown
    clock.t = 6.0
    assert engine.consider([detection(0)], names) is None  # identical scene
    assert speaker.spoken == ["I see a person."]


def test_new_object_triggers_new_sentence_after_interval():
    clock = Clock()
    speaker = FakeSpeaker()
    engine = make_engine(clock, speaker)
    names = ["person", "cup"]
    engine.consider([detection(0)], names)
    clock.t = 3.0
    text = engine.consider([detection(0), detection(1, 0.8)], names)
    assert text == "I see a person and a cup."
    assert speaker.spoken[-1] == text


def test_labels_mode():
    clock = Clock()
    speaker = FakeSpeaker()
    engine = make_engine(clock, speaker, mode="labels", min_interval=0.0, cooldown=0.0)
    assert engine.consider([detection(0), detection(1)], ["person", "cup"]) == "person, cup"
    clock.t = 1.0
    assert engine.consider([detection(0)], ["person", "cup"]) == "person"


def test_muted_engine_stays_silent():
    clock = Clock()
    speaker = FakeSpeaker()
    engine = make_engine(clock, speaker)
    engine.set_enabled(False)
    assert engine.consider([detection(0)], ["person"]) is None
    assert speaker.spoken == []
    assert speaker.stopped >= 1


def test_no_detections_is_silent():
    clock = Clock()
    speaker = FakeSpeaker()
    engine = make_engine(clock, speaker)
    assert engine.consider([], ["person"]) is None
    assert speaker.spoken == []


def test_null_speaker_is_safe():
    speaker = NullSpeaker()
    speaker.speak("hello")
    speaker.stop()
    speaker.shutdown()
    assert speaker.last_text == "hello"


def test_unknown_class_falls_back_to_object():
    clock = Clock()
    speaker = FakeSpeaker()
    engine = make_engine(clock, speaker)
    text = engine.consider([detection(42)], ["person"])
    assert text == "I see a object."
