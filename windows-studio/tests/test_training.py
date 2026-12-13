"""Training worker command construction and event parsing."""

from __future__ import annotations

from visionstudio.training.trainer import TrainingConfig, TrainingJob, training_available


def test_training_availability_reports_reason():
    available, reason = training_available()
    assert isinstance(available, bool)
    assert reason


def test_command_contains_dataset_and_hyperparameters():
    job = TrainingJob(
        TrainingConfig(
            data_yaml="dataset/data.yaml",
            base_model="yolov8n.pt",
            epochs=12,
            imgsz=512,
            batch=4,
            device="cpu",
            run_name="run_a",
            output_dir="runs",
        )
    )
    command = job._build_command()
    joined = " ".join(command)
    assert "visionstudio.training.worker" in joined
    assert "dataset/data.yaml" in joined
    assert "--epochs 12" in joined
    assert "--imgsz 512" in joined
    assert "--batch 4" in joined
    assert "--device cpu" in joined
    assert "--name run_a" in joined


def test_export_command():
    job = TrainingJob(
        TrainingConfig(
            data_yaml="",
            base_model="best.pt",
            export_only=True,
            weights="best.pt",
            export_path="models/model.onnx",
            imgsz=640,
        )
    )
    command = job._build_command()
    assert "--export-only" in command
    assert "--out" in command
    assert "models/model.onnx" in command


def test_json_event_parsing():
    assert TrainingJob._try_parse('{"type": "epoch", "epoch": 1}') == {
        "type": "epoch",
        "epoch": 1,
    }
    assert TrainingJob._try_parse("plain ultralytics log line") is None
    assert TrainingJob._try_parse("{not json}") is None
    assert TrainingJob._try_parse('{"no": "type"}') is None
