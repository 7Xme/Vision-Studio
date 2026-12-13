"""Geometry primitives shared by labeling, inference and narration.

Boxes are stored in *image pixel* coordinates while editing.  YOLO files use
normalized centre coordinates, converted at the storage boundary.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Box:
    """An editable bounding box in image pixel coordinates."""

    label_id: int
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        self.normalize_order()

    def normalize_order(self) -> None:
        if self.x2 < self.x1:
            self.x1, self.x2 = self.x2, self.x1
        if self.y2 < self.y1:
            self.y1, self.y2 = self.y2, self.y1

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0

    def contains(self, x: float, y: float, pad: float = 0.0) -> bool:
        return (
            self.x1 - pad <= x <= self.x2 + pad
            and self.y1 - pad <= y <= self.y2 + pad
        )

    def clamp(self, width: int, height: int) -> "Box":
        self.x1 = min(max(0.0, self.x1), float(width))
        self.y1 = min(max(0.0, self.y1), float(height))
        self.x2 = min(max(0.0, self.x2), float(width))
        self.y2 = min(max(0.0, self.y2), float(height))
        self.normalize_order()
        return self

    def translated(self, dx: float, dy: float) -> "Box":
        return Box(self.label_id, self.x1 + dx, self.y1 + dy, self.x2 + dx, self.y2 + dy)

    def scaled(self, sx: float, sy: float) -> "Box":
        return Box(
            self.label_id,
            self.x1 * sx,
            self.y1 * sy,
            self.x2 * sx,
            self.y2 * sy,
        )

    def to_normalized(self, width: int, height: int) -> tuple[float, float, float, float]:
        """Return ``(cx, cy, w, h)`` normalized to 0..1, matching YOLO files."""
        width = max(1, width)
        height = max(1, height)
        cx, cy = self.center
        return (
            cx / width,
            cy / height,
            self.width / width,
            self.height / height,
        )

    @classmethod
    def from_normalized(
        cls, label_id: int, cx: float, cy: float, w: float, h: float, width: int, height: int
    ) -> "Box":
        px, py = cx * width, cy * height
        pw, ph = w * width, h * height
        return cls(label_id, px - pw / 2.0, py - ph / 2.0, px + pw / 2.0, py + ph / 2.0)

    def as_tuple(self) -> tuple[int, float, float, float, float]:
        return (self.label_id, self.x1, self.y1, self.x2, self.y2)


@dataclass
class Detection:
    """A model prediction in original-frame pixel coordinates."""

    label_id: int
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    def as_box(self) -> Box:
        return Box(self.label_id, self.x1, self.y1, self.x2, self.y2)
