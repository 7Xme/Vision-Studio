"""Class lists and YOLO-format annotation I/O."""

from __future__ import annotations

import logging
from pathlib import Path

from .geometry import Box

log = logging.getLogger(__name__)

DEFAULT_CLASSES = ["object", "face"]

# Pleasant, high-contrast palette for annotation overlays.
PALETTE = [
    "#4CC9F0", "#F72585", "#F9C74F", "#43AA8B", "#B5179E",
    "#F9844A", "#90BE6D", "#577590", "#FF6B6B", "#8AC926",
    "#1982C4", "#FF924C", "#6A4C93", "#2EC4B6", "#E71D36",
]


def class_color(label_id: int) -> str:
    """Stable hex colour for a class index."""
    if label_id < 0:
        return PALETTE[0]
    return PALETTE[label_id % len(PALETTE)]


def load_classes(path: str | Path, fallback: list[str] | None = None) -> list[str]:
    file = Path(path)
    if not file.exists():
        return list(fallback or DEFAULT_CLASSES)
    classes = [line.strip() for line in file.read_text(encoding="utf-8").splitlines()]
    classes = [c for c in classes if c]
    return classes or list(fallback or DEFAULT_CLASSES)


def save_classes(path: str | Path, classes: list[str]) -> None:
    if not classes:
        raise ValueError("At least one class is required.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = [c.strip() for c in classes if c.strip()]
    if not clean:
        raise ValueError("At least one non-empty class is required.")
    path.write_text("\n".join(clean) + "\n", encoding="utf-8")


def read_yolo_labels(
    path: str | Path, image_width: int, image_height: int, class_count: int | None = None
) -> list[Box]:
    """Read a YOLO ``.txt`` file; malformed lines are skipped with a warning."""
    file = Path(path)
    if not file.exists():
        return []
    boxes: list[Box] = []
    for number, raw in enumerate(file.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            log.warning("%s:%d ignored (expected 5 values)", file.name, number)
            continue
        try:
            label_id = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:])
        except ValueError:
            log.warning("%s:%d ignored (non-numeric)", file.name, number)
            continue
        if class_count is not None and not 0 <= label_id < class_count:
            log.warning("%s:%d ignored (class %d out of range)", file.name, number, label_id)
            continue
        if w <= 0 or h <= 0:
            continue
        box = Box.from_normalized(label_id, cx, cy, w, h, image_width, image_height)
        boxes.append(box.clamp(image_width, image_height))
    return boxes


def write_yolo_labels(
    path: str | Path, boxes: list[Box], image_width: int, image_height: int
) -> None:
    """Write YOLO ``class cx cy w h`` lines atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for box in boxes:
        if box.area < 1.0:
            continue
        cx, cy, w, h = box.to_normalized(image_width, image_height)
        if w <= 0 or h <= 0:
            continue
        lines.append(f"{box.label_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    tmp.replace(path)
