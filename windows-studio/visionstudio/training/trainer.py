"""Subprocess-based training and ONNX export orchestration (Qt-free)."""

from __future__ import annotations

import importlib.util
import json
import logging
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

STUDIO_ROOT = Path(__file__).resolve().parents[2]


def training_available() -> tuple[bool, str]:
    """Return ``(available, reason)`` for the optional training stack."""
    missing = [name for name in ("ultralytics", "torch") if importlib.util.find_spec(name) is None]
    if missing:
        return False, (
            "Training stack missing (" + ", ".join(missing) + "). "
            "Install it with: py -m pip install -r requirements-training.txt"
        )
    return True, "Ultralytics + PyTorch ready."


@dataclass
class TrainingConfig:
    data_yaml: str
    base_model: str = "yolov8n.pt"
    epochs: int = 30
    imgsz: int = 640
    batch: int = 8
    device: str = "auto"
    run_name: str = ""
    output_dir: str = ""
    export_onnx: bool = True
    export_only: bool = False
    weights: str = ""
    export_path: str = ""

    def effective_run_name(self) -> str:
        return self.run_name.strip() or datetime.now().strftime("train_%Y%m%d_%H%M%S")


@dataclass
class TrainingResult:
    ok: bool
    message: str
    best_pt: str = ""
    onnx: str = ""
    run_dir: str = ""


class TrainingJob:
    """Runs the worker module and streams JSON events on a background thread."""

    def __init__(
        self,
        config: TrainingConfig,
        on_event: Callable[[dict], None] | None = None,
        on_log: Callable[[str], None] | None = None,
        on_finished: Callable[[TrainingResult], None] | None = None,
        timeout: float | None = None,
    ) -> None:
        self.config = config
        self.on_event = on_event or (lambda event: None)
        self.on_log = on_log or (lambda line: None)
        self.on_finished = on_finished or (lambda result: None)
        self.timeout = timeout
        self._process: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._stop_requested = threading.Event()
        self._events: list[dict] = []

    @property
    def is_running(self) -> bool:
        process = self._process
        return bool(process and process.poll() is None)

    @property
    def events(self) -> list[dict]:
        return list(self._events)

    def start(self) -> None:
        if self.is_running:
            return
        command = self._build_command()
        log.info("Starting training: %s", " ".join(command))
        creationflags = 0
        if sys.platform == "win32":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._process = subprocess.Popen(
            command,
            cwd=str(STUDIO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creationflags,
        )
        self._thread = threading.Thread(target=self._read_output, name="training-output", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_requested.set()
        process = self._process
        if process and process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        self.on_log("Cancellation requested.")

    def _build_command(self) -> list[str]:
        cfg = self.config
        if cfg.export_only:
            command = [
                sys.executable,
                "-m",
                "visionstudio.training.worker",
                "--export-only",
                "--weights",
                cfg.weights or cfg.base_model,
                "--imgsz",
                str(cfg.imgsz),
            ]
            if cfg.export_path:
                command += ["--out", cfg.export_path]
            return command

        output_dir = cfg.output_dir or str(STUDIO_ROOT / "runs")
        return [
            sys.executable,
            "-m",
            "visionstudio.training.worker",
            "--data",
            cfg.data_yaml,
            "--base",
            cfg.base_model,
            "--epochs",
            str(cfg.epochs),
            "--imgsz",
            str(cfg.imgsz),
            "--batch",
            str(cfg.batch),
            "--device",
            cfg.device or "auto",
            "--project",
            output_dir,
            "--name",
            cfg.effective_run_name(),
        ]

    def _read_output(self) -> None:
        assert self._process is not None
        process = self._process
        last_message = ""
        try:
            for line in process.stdout or []:
                if self._stop_requested.is_set():
                    break
                line = line.rstrip()
                if not line:
                    continue
                parsed = self._try_parse(line)
                if parsed is None:
                    self.on_log(line)
                    continue
                self._events.append(parsed)
                if parsed.get("type") == "error":
                    last_message = str(parsed.get("message", "Training failed"))
                self.on_event(parsed)
        finally:
            code = process.wait()
            output = ""
            if process.stdout:
                try:
                    output = process.stdout.read() or ""
                except Exception:  # noqa: BLE001
                    output = ""
            done = next((e for e in reversed(self._events) if e.get("type") == "done"), None)
            if self._stop_requested.is_set():
                result = TrainingResult(False, "Training cancelled.")
            elif done is not None and code == 0:
                result = TrainingResult(
                    True,
                    "Training finished.",
                    best_pt=str(done.get("best_pt", "")),
                    onnx=str(done.get("onnx", "")),
                    run_dir=str(done.get("run_dir", "")),
                )
            else:
                result = TrainingResult(
                    False,
                    last_message or (output.strip().splitlines()[-1] if output.strip() else f"Worker exited with code {code}."),
                )
            self.on_finished(result)

    @staticmethod
    def _try_parse(line: str) -> dict | None:
        stripped = line.strip()
        if not stripped.startswith("{"):
            return None
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            return None
        if isinstance(payload, dict) and "type" in payload:
            return payload
        return None


def export_onnx(
    weights: str | Path,
    destination: str | Path,
    imgsz: int = 640,
    on_event: Callable[[dict], None] | None = None,
    on_log: Callable[[str], None] | None = None,
    wait: bool = True,
) -> TrainingResult:
    """Export an existing ``.pt`` file (synchronous when ``wait=True``)."""
    job = TrainingJob(
        TrainingConfig(
            data_yaml="",
            base_model=str(weights),
            export_only=True,
            weights=str(weights),
            export_path=str(destination),
            imgsz=imgsz,
        ),
        on_event=on_event,
        on_log=on_log,
    )
    result: list[TrainingResult] = []
    job.on_finished = result.append
    job.start()
    if wait:
        thread = job._thread
        if thread:
            thread.join()
        return result[0] if result else TrainingResult(False, "Export did not start.")
    return TrainingResult(True, "Export started.")


def adopt_export(onnx_path: str | Path, models_dir: str | Path, name: str = "model.onnx") -> Path:
    """Copy an exported model into the project's models folder."""
    source = Path(onnx_path)
    if not source.exists():
        raise FileNotFoundError(f"Exported model missing: {source}")
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    destination = models_dir / name
    shutil.copy2(source, destination)
    classes_src = source.with_name("classes.txt")
    if classes_src.exists():
        shutil.copy2(classes_src, models_dir / "classes.txt")
    return destination
