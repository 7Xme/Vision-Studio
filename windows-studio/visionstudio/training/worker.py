"""Standalone Ultralytics training / export worker.

Run in a subprocess so PyTorch never blocks or destabilises the studio UI::

    py -m visionstudio.training.worker --data dataset/data.yaml --base yolov8n.pt \
        --epochs 30 --imgsz 640 --batch 8 --project runs --name train_001

Progress is emitted as JSON lines on stdout.  Human-readable Ultralytics logs
also go to stdout and are ignored by the parent unless no JSON is present.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def emit(payload: dict) -> None:
    print(json.dumps(payload, default=float), flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Vision Studio training worker")
    parser.add_argument("--data", help="Path to YOLO data.yaml (training mode)")
    parser.add_argument("--base", default="yolov8n.pt", help="Base model or existing .pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--project", default="runs")
    parser.add_argument("--name", default="train")
    parser.add_argument("--export-only", action="store_true", help="Export an existing .pt to ONNX")
    parser.add_argument("--weights", help="Weights for --export-only mode")
    parser.add_argument("--out", help="Output .onnx path for --export-only mode")
    return parser.parse_args(argv)


def epoch_callback(trainer) -> None:
    metrics: dict[str, float] = {}
    for key, value in dict(getattr(trainer, "metrics", {}) or {}).items():
        try:
            metrics[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    loss = None
    try:
        items = [float(v) for v in (trainer.loss_items or [])]
        loss = sum(items) / len(items) if items else None
    except (TypeError, ValueError):
        pass
    emit(
        {
            "type": "epoch",
            "epoch": int(getattr(trainer, "epoch", 0)) + 1,
            "epochs": int(getattr(trainer, "epochs", 0)),
            "loss": loss,
            "metrics": metrics,
        }
    )


def run_training(args: argparse.Namespace) -> int:
    from ultralytics import YOLO

    emit({"type": "status", "message": f"Loading base model {args.base}"})
    model = YOLO(args.base)
    model.add_callback("on_train_epoch_end", epoch_callback)
    device = None if args.device in ("", "auto") else args.device

    emit({"type": "status", "message": "Training started"})
    try:
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
            project=args.project,
            name=args.name,
            exist_ok=True,
            verbose=True,
            plots=False,
        )
    except Exception as exc:  # noqa: BLE001 - reported to the UI
        emit({"type": "error", "message": f"Training failed: {exc}"})
        return 2

    best = Path(getattr(model.trainer, "best", "") or "")
    if not best.exists():
        # Fall back to the conventional location.
        candidate = Path(args.project) / args.name / "weights" / "best.pt"
        best = candidate if candidate.exists() else Path("")
    run_dir = Path(getattr(model.trainer, "save_dir", Path(args.project) / args.name))
    emit({"type": "status", "message": f"Training finished. Best weights: {best}"})

    onnx_path = ""
    if best.exists():
        try:
            exported = model.export(format="onnx", imgsz=args.imgsz, opset=12, simplify=True)
            onnx_path = str(exported)
            emit({"type": "status", "message": f"Exported ONNX: {onnx_path}"})
        except Exception as exc:  # noqa: BLE001 - training result is still valid
            emit({"type": "warning", "message": f"ONNX export failed: {exc}"})

    emit(
        {
            "type": "done",
            "best_pt": str(best) if best.exists() else "",
            "onnx": onnx_path,
            "run_dir": str(run_dir),
        }
    )
    return 0


def run_export(args: argparse.Namespace) -> int:
    from ultralytics import YOLO

    weights = Path(args.weights or "")
    if not weights.exists():
        emit({"type": "error", "message": f"Weights not found: {weights}"})
        return 2
    emit({"type": "status", "message": f"Exporting {weights.name} to ONNX"})
    try:
        model = YOLO(str(weights))
        exported = model.export(format="onnx", imgsz=args.imgsz, opset=12, simplify=True)
        exported_path = Path(str(exported))
        if args.out and exported_path.exists():
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            if exported_path.resolve() != out.resolve():
                out.write_bytes(exported_path.read_bytes())
            exported_path = out
        emit({"type": "done", "onnx": str(exported_path), "best_pt": str(weights)})
        return 0
    except Exception as exc:  # noqa: BLE001
        emit({"type": "error", "message": f"Export failed: {exc}"})
        return 2


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        emit(
            {
                "type": "error",
                "message": "Ultralytics is not installed. Run: py -m pip install -r requirements-training.txt",
            }
        )
        return 3

    if args.export_only:
        return run_export(args)
    if not args.data:
        emit({"type": "error", "message": "--data is required for training"})
        return 3
    return run_training(args)


if __name__ == "__main__":
    sys.exit(main())
