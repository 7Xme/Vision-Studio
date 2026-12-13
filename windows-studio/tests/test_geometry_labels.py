"""Geometry and YOLO annotation round-trips."""

from __future__ import annotations

import pytest

from visionstudio.core.geometry import Box, Detection
from visionstudio.core.labels import (
    class_color,
    load_classes,
    read_yolo_labels,
    save_classes,
    write_yolo_labels,
)
from visionstudio.core.scene import describe_scene


def test_box_normalizes_order_and_clamps():
    box = Box(1, 90, 80, 10, 5)
    assert (box.x1, box.y1, box.x2, box.y2) == (10, 5, 90, 80)
    box.clamp(50, 40)
    assert box.x2 == 50 and box.y2 == 40
    assert box.area > 0


def test_box_normalized_roundtrip():
    box = Box(2, 100, 50, 300, 250)
    cx, cy, width, height = box.to_normalized(400, 500)
    restored = Box.from_normalized(2, cx, cy, width, height, 400, 500)
    assert restored.x1 == pytest.approx(100)
    assert restored.y2 == pytest.approx(250)
    assert restored.label_id == 2


def test_yolo_write_and_read(tmp_path):
    path = tmp_path / "labels.txt"
    boxes = [Box(0, 10, 20, 110, 120), Box(1, 200, 30, 300, 130)]
    write_yolo_labels(path, boxes, 400, 240)
    loaded = read_yolo_labels(path, 400, 240, class_count=2)
    assert len(loaded) == 2
    assert loaded[0].label_id == 0
    assert loaded[0].x1 == pytest.approx(10, abs=0.01)
    assert loaded[1].x2 == pytest.approx(300, abs=0.01)


def test_yolo_reader_skips_malformed_and_out_of_range(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text(
        "0 0.5 0.5 0.2 0.2\n"
        "broken line\n"
        "9 0.5 0.5 0.2 0.2\n"
        "1 0.5 0.5 0 0.2\n",
        encoding="utf-8",
    )
    boxes = read_yolo_labels(path, 100, 100, class_count=2)
    assert len(boxes) == 1
    assert boxes[0].label_id == 0


def test_yolo_missing_file_returns_empty(tmp_path):
    assert read_yolo_labels(tmp_path / "missing.txt", 100, 100) == []


def test_classes_roundtrip_and_defaults(tmp_path):
    path = tmp_path / "classes.txt"
    save_classes(path, ["person", "cup"])
    assert load_classes(path) == ["person", "cup"]
    missing = load_classes(tmp_path / "none.txt", fallback=["x"])
    assert missing == ["x"]


def test_class_color_is_stable():
    assert class_color(0) == class_color(0)
    assert class_color(0) != class_color(1)


def test_describe_scene_counts_and_pluralizes():
    person = Detection(0, 0.9, 0, 0, 10, 10)
    cup = Detection(1, 0.8, 0, 0, 5, 5)
    assert describe_scene([person], ["person", "cup"]) == "I see a person."
    assert describe_scene([person, person], ["person", "cup"]) == "I see 2 persons."
    assert describe_scene(
        [person, person, cup], ["person", "cup"]
    ) == "I see 2 persons and a cup."
    assert describe_scene([], ["person"]) == ""
