"""Scene description helpers for the narration engine."""

from __future__ import annotations

from collections import Counter

from .geometry import Detection


def _plural(name: str, count: int) -> str:
    if count <= 1:
        return name
    if name.endswith(("s", "x", "z", "ch", "sh")):
        return name + "es"
    if name.endswith("y") and len(name) > 1 and name[-2] not in "aeiou":
        return name[:-1] + "ies"
    return name + "s"


def describe_scene(
    detections: list[Detection], class_names: list[str], max_items: int = 3
) -> str:
    """Turn detections into one short spoken sentence.

    ``describe_scene([person, person, cup], [...])`` -> ``"I see 2 persons and a cup."``
    """
    if not detections:
        return ""

    names = [class_names[d.label_id] if 0 <= d.label_id < len(class_names) else "object" for d in detections]
    counts = Counter(names)
    # Most frequent first, then highest confidence for tie-breaking.
    best_conf: dict[str, float] = {}
    for name, det in zip(names, detections):
        best_conf[name] = max(best_conf.get(name, 0.0), det.confidence)
    ordered = sorted(counts, key=lambda n: (counts[n], best_conf[n]), reverse=True)[:max_items]

    phrases = []
    for name in ordered:
        count = counts[name]
        if count == 1:
            phrases.append(f"a {name}")
        else:
            phrases.append(f"{count} {_plural(name, count)}")

    if len(phrases) == 1:
        body = phrases[0]
    else:
        body = ", ".join(phrases[:-1]) + " and " + phrases[-1]
    return f"I see {body}."
