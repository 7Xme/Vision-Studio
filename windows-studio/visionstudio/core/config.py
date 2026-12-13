"""Persisted application settings (JSON in %APPDATA%/VisionStudio)."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

log = logging.getLogger(__name__)


def config_dir() -> Path:
    base = os.environ.get("APPDATA") or os.path.expanduser("~/.config")
    return Path(base) / "VisionStudio"


@dataclass
class AppConfig:
    last_project: str = ""
    stream_url: str = "http://192.168.1.10:8080/stream"
    webcam_index: int = 0
    image_folder: str = ""
    model_path: str = ""
    source_kind: str = "android"
    confidence: float = 0.35
    iou_threshold: float = 0.45
    inference_fps: float = 8.0
    narration_enabled: bool = True
    narration_cooldown: float = 4.0
    narration_min_interval: float = 2.5
    narration_mode: str = "scene"
    tts_engine: str = "auto"  # auto | windows | piper
    piper_model_path: str = ""
    auto_split_ratio: float = 0.2
    last_training_base: str = "yolov8n.pt"

    @classmethod
    def load(cls, path: Path | None = None) -> "AppConfig":
        path = path or config_dir() / "config.json"
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("Ignoring unreadable config %s: %s", path, exc)
            return cls()
        known = {f.name for f in fields(cls)}
        values = {k: v for k, v in raw.items() if k in known}
        try:
            return cls(**values)
        except TypeError:
            return cls()

    def save(self, path: Path | None = None) -> None:
        path = path or config_dir() / "config.json"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
            tmp.replace(path)
        except OSError as exc:
            log.warning("Could not save settings: %s", exc)
