"""Project storage: images, YOLO annotations, classes and dataset export.

Layout on disk::

    MyProject/
    ├─ project.json
    ├─ classes.txt
    ├─ images/          # collected frames
    ├─ labels/          # one YOLO .txt per image
    ├─ models/          # exported .onnx models
    ├─ runs/            # training runs
    └─ dataset/         # generated YOLO dataset (train/val + data.yaml)
"""

from __future__ import annotations

import io
import json
import logging
import random
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

from .geometry import Box
from .labels import (
    DEFAULT_CLASSES,
    load_classes,
    read_yolo_labels,
    save_classes,
    write_yolo_labels,
)

log = logging.getLogger(__name__)

PROJECT_FILE = "project.json"
IMAGES_DIR = "images"
LABELS_DIR = "labels"
MODELS_DIR = "models"
RUNS_DIR = "runs"
DATASET_DIR = "dataset"
SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

_SCHEMA_VERSION = 1


class ProjectError(RuntimeError):
    """Raised for user-correctable project problems (empty dataset, bad files...)."""


@dataclass
class DatasetSummary:
    root: Path
    yaml_path: Path
    train_images: int
    val_images: int
    classes: list[str]
    labeled_images: int
    total_boxes: int

    @property
    def total_images(self) -> int:
        return self.train_images + self.val_images


@dataclass
class ProjectStats:
    total_images: int = 0
    labeled_images: int = 0
    total_boxes: int = 0
    boxes_per_class: dict[int, int] = field(default_factory=dict)

    def as_text(self, classes: Sequence[str]) -> str:
        if self.total_images == 0:
            return "No images yet - capture frames or import a folder."
        unlabeled = self.total_images - self.labeled_images
        parts = [
            f"{self.total_images} images",
            f"{self.labeled_images} labeled",
            f"{unlabeled} unlabeled",
            f"{self.total_boxes} boxes",
        ]
        return "  •  ".join(parts)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_slug(value: str, fallback: str = "project") -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip()).strip("._-")
    return slug or fallback


class Project:
    """A folder-backed dataset project."""

    def __init__(self, root: Path, meta: dict) -> None:
        self.root = Path(root)
        self._meta = meta
        self._size_cache: dict[str, tuple[int, int]] = {}

    # ------------------------------------------------------------------ setup
    @classmethod
    def create(cls, root: str | Path, name: str, classes: Sequence[str] | None = None) -> "Project":
        root = Path(root)
        if root.exists() and any(root.iterdir()):
            raise ProjectError(f"Folder is not empty: {root}")
        root.mkdir(parents=True, exist_ok=True)
        clean_classes = [c.strip() for c in (classes or DEFAULT_CLASSES) if c.strip()]
        if not clean_classes:
            raise ProjectError("A project needs at least one class.")
        meta = {
            "schema": _SCHEMA_VERSION,
            "name": name.strip() or root.name,
            "created": _now_iso(),
            "classes": clean_classes,
            "images": [],
        }
        project = cls(root, meta)
        project._ensure_layout()
        project.save()
        return project

    @classmethod
    def open(cls, root: str | Path) -> "Project":
        root = Path(root)
        meta_path = root / PROJECT_FILE
        if not meta_path.exists():
            raise ProjectError(f"Not a Vision Studio project (missing {PROJECT_FILE}): {root}")
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProjectError(f"Cannot read {meta_path.name}: {exc}") from exc
        if not isinstance(meta.get("images"), list):
            meta["images"] = []
        if not meta.get("classes"):
            meta["classes"] = load_classes(root / "classes.txt")
        project = cls(root, meta)
        project._ensure_layout()
        project._sync_with_disk()
        return project

    def _ensure_layout(self) -> None:
        for folder in (IMAGES_DIR, LABELS_DIR, MODELS_DIR, RUNS_DIR):
            (self.root / folder).mkdir(parents=True, exist_ok=True)
        save_classes(self.root / "classes.txt", self.classes)

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        meta_path = self.root / PROJECT_FILE
        tmp = meta_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._meta, indent=2), encoding="utf-8")
        tmp.replace(meta_path)
        save_classes(self.root / "classes.txt", self.classes)

    def _sync_with_disk(self) -> None:
        """Drop missing files, append images found on disk but not yet indexed."""
        images_dir = self.root / IMAGES_DIR
        disk = {p.name for p in images_dir.iterdir() if p.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES}
        indexed = [name for name in self._meta["images"] if name in disk]
        for extra in sorted(disk - set(indexed)):
            indexed.append(extra)
        if indexed != self._meta["images"]:
            self._meta["images"] = indexed
            self.save()

    # --------------------------------------------------------------- metadata
    @property
    def name(self) -> str:
        return str(self._meta.get("name") or self.root.name)

    @name.setter
    def name(self, value: str) -> None:
        self._meta["name"] = value.strip() or self.root.name
        self.save()

    @property
    def classes(self) -> list[str]:
        return list(self._meta.get("classes") or [])

    @classes.setter
    def classes(self, value: Sequence[str]) -> None:
        clean = [c.strip() for c in value if c.strip()]
        if not clean:
            raise ProjectError("A project needs at least one class.")
        self._meta["classes"] = clean
        self.save()

    @property
    def images(self) -> list[str]:
        return list(self._meta.get("images") or [])

    def image_path(self, name: str) -> Path:
        return self.root / IMAGES_DIR / name

    def label_path(self, name: str) -> Path:
        return self.root / LABELS_DIR / f"{Path(name).stem}.txt"

    # ----------------------------------------------------------------- images
    def image_size(self, name: str) -> tuple[int, int]:
        if name in self._size_cache:
            return self._size_cache[name]
        path = self.image_path(name)
        if not path.exists():
            raise ProjectError(f"Image is missing: {name}")
        try:
            from PIL import Image

            with Image.open(path) as image:
                size = image.size
        except Exception as exc:  # noqa: BLE001 - surface any decoder failure
            raise ProjectError(f"Cannot read image {name}: {exc}") from exc
        self._size_cache[name] = size
        return size

    def add_image_bytes(self, data: bytes, prefix: str = "frame") -> str:
        """Validate and store JPEG/PNG bytes, returning the new file name."""
        try:
            from PIL import Image

            with Image.open(io.BytesIO(data)) as image:
                image.load()
                if image.mode not in ("RGB", "L"):
                    image = image.convert("RGB")
                size = image.size
                if size[0] < 16 or size[1] < 16:
                    raise ProjectError("Frame is too small.")
                out = io.BytesIO()
                image.save(out, format="JPEG", quality=92)
        except ProjectError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ProjectError(f"Captured frame is not a valid image: {exc}") from exc

        name = self._next_name(prefix)
        (self.root / IMAGES_DIR / name).write_bytes(out.getvalue())
        self._size_cache[name] = size
        self._meta["images"].append(name)
        self.save()
        return name

    def add_image_array(self, frame, prefix: str = "frame") -> str:  # numpy BGR/RGB array
        try:
            import numpy as np
            from PIL import Image
        except ImportError as exc:  # pragma: no cover - deps are required
            raise ProjectError("numpy/Pillow are required to store frames.") from exc
        array = np.asarray(frame)
        if array.ndim == 3 and array.shape[2] == 3:
            array = array[:, :, ::-1]  # BGR -> RGB
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        image = Image.fromarray(array)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=92)
        return self.add_image_bytes(buffer.getvalue(), prefix=prefix)

    def import_images(self, paths: Iterable[str | Path], prefix: str = "img") -> list[str]:
        imported: list[str] = []
        for raw in paths:
            path = Path(raw)
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
                continue
            try:
                imported.append(self.add_image_bytes(path.read_bytes(), prefix=prefix))
            except ProjectError as exc:
                log.warning("Skipping %s: %s", path, exc)
        return imported

    def add_frame_from_file(self, path: str | Path, prefix: str = "frame") -> str:
        path = Path(path)
        return self.add_image_bytes(path.read_bytes(), prefix=prefix)

    def _next_name(self, prefix: str) -> str:
        slug = _safe_slug(prefix, "frame")
        existing = set(self.images)
        index = 1
        while f"{slug}_{index:05d}.jpg" in existing:
            index += 1
        return f"{slug}_{index:05d}.jpg"

    def delete_image(self, name: str) -> None:
        self.delete_images([name])

    def delete_images(self, names: Iterable[str]) -> int:
        """Delete several images and their label files, saving project.json once.

        Unknown names are ignored, so a stale selection never raises.
        """
        targets = [name for name in dict.fromkeys(names) if name in self.images]
        if not targets:
            return 0
        for name in targets:
            try:
                self.image_path(name).unlink(missing_ok=True)
                self.label_path(name).unlink(missing_ok=True)
            except OSError as exc:
                log.warning("Could not delete %s: %s", name, exc)
            self._size_cache.pop(name, None)
        removed = set(targets)
        self._meta["images"] = [n for n in self.images if n not in removed]
        self.save()
        return len(targets)

    # ------------------------------------------------------------ annotations
    def load_boxes(self, name: str) -> list[Box]:
        width, height = self.image_size(name)
        return read_yolo_labels(self.label_path(name), width, height, len(self.classes))

    def save_boxes(self, name: str, boxes: Sequence[Box]) -> None:
        width, height = self.image_size(name)
        write_yolo_labels(self.label_path(name), list(boxes), width, height)

    def is_labeled(self, name: str) -> bool:
        path = self.label_path(name)
        return path.exists() and path.stat().st_size > 1

    # ----------------------------------------------------------------- classes
    def add_class(self, name: str) -> int:
        clean = name.strip()
        if not clean:
            raise ProjectError("Class name cannot be empty.")
        classes = self.classes
        if clean.lower() in (c.lower() for c in classes):
            raise ProjectError(f"Class '{clean}' already exists.")
        classes.append(clean)
        self.classes = classes
        return len(classes) - 1

    def rename_class(self, index: int, new_name: str) -> None:
        classes = self.classes
        if not 0 <= index < len(classes):
            raise ProjectError("Invalid class index.")
        clean = new_name.strip()
        if not clean:
            raise ProjectError("Class name cannot be empty.")
        classes[index] = clean
        self.classes = classes

    def remove_class(self, index: int, delete_boxes: bool = True) -> None:
        """Remove a class and (by default) every box that used it.

        Remaining boxes are re-indexed so annotation files stay valid.
        """
        classes = self.classes
        if len(classes) <= 1:
            raise ProjectError("A project needs at least one class.")
        if not 0 <= index < len(classes):
            raise ProjectError("Invalid class index.")
        for name in self.images:
            boxes = self.load_boxes(name)
            changed = False
            kept: list[Box] = []
            for box in boxes:
                if box.label_id == index:
                    changed = True
                    if not delete_boxes:
                        continue
                    continue
                if box.label_id > index:
                    box.label_id -= 1
                    changed = True
                kept.append(box)
            if changed:
                self.save_boxes(name, kept)
        classes.pop(index)
        self.classes = classes

    # ------------------------------------------------------------------- stats
    def stats(self) -> ProjectStats:
        stats = ProjectStats(total_images=len(self.images))
        stats.boxes_per_class = {i: 0 for i in range(len(self.classes))}
        for name in self.images:
            if not self.is_labeled(name):
                continue
            try:
                boxes = self.load_boxes(name)
            except ProjectError as exc:
                log.warning("Cannot read labels for %s: %s", name, exc)
                continue
            if not boxes:
                continue
            stats.labeled_images += 1
            stats.total_boxes += len(boxes)
            for box in boxes:
                stats.boxes_per_class[box.label_id] = stats.boxes_per_class.get(box.label_id, 0) + 1
        return stats

    # ----------------------------------------------------------- dataset split
    def prepare_dataset(self, val_ratio: float = 0.2, seed: int = 42) -> DatasetSummary:
        """Export a YOLO dataset folder and ``data.yaml`` for Ultralytics."""
        labeled = [name for name in self.images if self.is_labeled(name)]
        if not labeled:
            raise ProjectError(
                "The dataset has no labeled images. Draw at least one bounding box in the Labeling tab."
            )
        if len(self.classes) == 0:
            raise ProjectError("The project has no classes.")

        val_ratio = min(max(float(val_ratio), 0.0), 0.9)
        names = list(labeled)
        random.Random(seed).shuffle(names)
        val_count = int(round(len(names) * val_ratio))
        if val_ratio > 0:
            val_count = max(1, val_count)
            val_count = min(val_count, max(1, len(names) - 1))
        else:
            val_count = 0
        val_names = names[:val_count]
        train_names = names[val_count:]
        if not train_names:  # single image project
            train_names = names[:1]
            val_names = names[:1]

        dataset_root = self.root / DATASET_DIR
        for sub in ("images/train", "images/val", "labels/train", "labels/val"):
            folder = dataset_root / sub
            folder.mkdir(parents=True, exist_ok=True)
        # Regenerate cleanly so stale files never leak into training.
        for sub in ("images/train", "images/val", "labels/train", "labels/val"):
            for old in (dataset_root / sub).glob("*"):
                if old.is_file():
                    old.unlink()

        def copy_split(items: Sequence[str], split: str) -> None:
            for name in items:
                shutil.copy2(self.image_path(name), dataset_root / "images" / split / name)
                shutil.copy2(self.label_path(name), dataset_root / "labels" / split / self.label_path(name).name)

        copy_split(train_names, "train")
        copy_split(val_names, "val")

        save_classes(dataset_root / "classes.txt", self.classes)
        yaml_path = dataset_root / "data.yaml"
        yaml_lines = [
            f"path: {dataset_root.as_posix()}",
            "train: images/train",
            "val: images/val",
            f"nc: {len(self.classes)}",
            "names:",
        ]
        for index, class_name in enumerate(self.classes):
            escaped = class_name.replace("'", "''")
            yaml_lines.append(f"  {index}: '{escaped}'")
        yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

        stats = self.stats()
        return DatasetSummary(
            root=dataset_root,
            yaml_path=yaml_path,
            train_images=len(set(train_names)),
            val_images=len(set(val_names)),
            classes=self.classes,
            labeled_images=stats.labeled_images,
            total_boxes=stats.total_boxes,
        )

    # ------------------------------------------------------------------- paths
    @property
    def models_dir(self) -> Path:
        return self.root / MODELS_DIR

    @property
    def runs_dir(self) -> Path:
        return self.root / RUNS_DIR

    @property
    def dataset_yaml(self) -> Path:
        return self.root / DATASET_DIR / "data.yaml"
