"""Training & ONNX export tab: dataset prep, Ultralytics run, export."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QObject, QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..core.config import AppConfig
from ..core.project import DatasetSummary, Project, ProjectError
from ..training.trainer import (
    TrainingConfig,
    TrainingJob,
    TrainingResult,
    adopt_export,
    training_available,
)
from . import theme
from .widgets import Card, KeyValueRow, LogConsole, StatTile, badge, divider, scroll_column

log = logging.getLogger(__name__)


class _Bridge(QObject):
    event = Signal(object)
    log = Signal(str)
    finished = Signal(object)


class TrainingTab(QWidget):
    modelReady = Signal(str)
    datasetPrepared = Signal(object)

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self.project: Project | None = None
        self._job: TrainingJob | None = None
        self._suppress_finish = False
        self._data_yaml = ""
        self._last_best = ""
        self._build_ui()

        self._bridge = _Bridge()
        self._bridge.event.connect(self._on_event)
        self._bridge.log.connect(self._on_log)
        self._bridge.finished.connect(self._on_finished)

    # ------------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(14)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        title = QLabel("Training & ONNX Export")
        title.setObjectName("H1")
        subtitle = QLabel("Fine-tune a lightweight YOLO detector on your labels, then export to ONNX.")
        subtitle.setObjectName("Muted")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        header.addLayout(titles)
        header.addStretch(1)
        self.ready_badge = badge("Checking stack…")
        header.addWidget(self.ready_badge, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(14)

        left = QVBoxLayout()
        left.setSpacing(14)
        left.addWidget(self._dataset_card())
        left.addWidget(self._train_config_card())
        left.addWidget(self._export_card())
        left.addStretch(1)
        left_widget = QWidget()
        left_widget.setLayout(left)
        body.addWidget(scroll_column(left_widget, 400))

        right = QVBoxLayout()
        right.setSpacing(14)
        right.addWidget(self._progress_card())
        right.addWidget(self._result_card())
        log_card = Card("Training log", "Live output from the training worker")
        self.log = LogConsole(timestamps=True)
        log_card.add(self.log, 1)
        log_row = QHBoxLayout()
        clear_log = QPushButton("Clear log")
        clear_log.setObjectName("Ghost")
        clear_log.clicked.connect(self.log.clear)
        open_runs = QPushButton("Open runs folder")
        open_runs.setObjectName("Ghost")
        open_runs.clicked.connect(self._open_runs)
        log_row.addWidget(clear_log)
        log_row.addWidget(open_runs)
        log_row.addStretch(1)
        log_card.add_layout(log_row)
        right.addWidget(log_card, 1)
        body.addLayout(right, 1)
        root.addLayout(body, 1)

        self._refresh_stack_state()

    def _dataset_card(self) -> Card:
        card = Card("Dataset", "YOLO export with an 80/20 train-validation split")
        row = QHBoxLayout()
        row.setSpacing(10)
        self.stat_images = StatTile("Images", "0")
        self.stat_labeled = StatTile("Labeled", "0")
        self.stat_boxes = StatTile("Boxes", "0")
        row.addWidget(self.stat_images)
        row.addWidget(self.stat_labeled)
        row.addWidget(self.stat_boxes)
        card.add_layout(row)

        split_row = QHBoxLayout()
        split_row.setSpacing(8)
        split_label = QLabel("Validation")
        split_label.setObjectName("Muted")
        self.split_spin = QDoubleSpinBox()
        self.split_spin.setRange(0.0, 0.5)
        self.split_spin.setSingleStep(0.05)
        self.split_spin.setDecimals(2)
        self.split_spin.setValue(self.config.auto_split_ratio)
        self.split_spin.setSuffix(" ratio")
        split_row.addWidget(split_label)
        split_row.addStretch(1)
        split_row.addWidget(self.split_spin)
        card.add_layout(split_row)

        self.prepare_button = QPushButton("Prepare dataset")
        self.prepare_button.clicked.connect(self._prepare_dataset)
        card.add(self.prepare_button)
        self.dataset_info = QLabel("Not prepared yet.")
        self.dataset_info.setObjectName("Dim")
        self.dataset_info.setWordWrap(True)
        card.add(self.dataset_info)
        self.dataset_yaml_label = KeyValueRow("data.yaml", "-")
        card.add(self.dataset_yaml_label)
        return card

    def _train_config_card(self) -> Card:
        card = Card("Training run")
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)

        grid.addWidget(self._form_label("Base model"), 0, 0)
        self.base_combo = QComboBox()
        self.base_combo.setEditable(True)
        self.base_combo.addItems(["yolov8n.pt", "yolov8s.pt", "yolo11n.pt", "yolo11s.pt"])
        self.base_combo.setCurrentText(self.config.last_training_base)
        grid.addWidget(self.base_combo, 1, 0, 1, 4)

        grid.addWidget(self._form_label("Epochs"), 2, 0)
        grid.addWidget(self._form_label("Image size"), 2, 2)
        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 1000)
        self.epochs_spin.setValue(40)
        grid.addWidget(self.epochs_spin, 3, 0, 1, 2)
        self.imgsz_combo = QComboBox()
        self.imgsz_combo.addItems(["320", "416", "512", "640"])
        self.imgsz_combo.setCurrentText("640")
        grid.addWidget(self.imgsz_combo, 3, 2, 1, 2)

        grid.addWidget(self._form_label("Batch"), 4, 0)
        grid.addWidget(self._form_label("Device"), 4, 2)
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 128)
        self.batch_spin.setValue(8)
        grid.addWidget(self.batch_spin, 5, 0, 1, 2)
        self.device_combo = QComboBox()
        self.device_combo.setEditable(True)
        self.device_combo.addItems(["auto", "cpu", "0"])
        grid.addWidget(self.device_combo, 5, 2, 1, 2)
        card.add_layout(grid)

        self.export_check = QCheckBox("Export ONNX when training completes")
        self.export_check.setChecked(True)
        card.add(self.export_check)

        self.stack_hint = QLabel("")
        self.stack_hint.setObjectName("Dim")
        self.stack_hint.setWordWrap(True)
        card.add(self.stack_hint)
        card.add(divider())

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.train_button = QPushButton("Start training")
        self.train_button.setObjectName("Primary")
        self.train_button.clicked.connect(self._start_training)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("Danger")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._cancel)
        buttons.addWidget(self.train_button, 1)
        buttons.addWidget(self.cancel_button)
        card.add_layout(buttons)
        return card

    @staticmethod
    def _form_label(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("Muted")
        return label

    def _export_card(self) -> Card:
        card = Card("Export weights", "Convert an existing .pt checkpoint to ONNX")
        form = QFormLayout()
        form.setSpacing(8)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        weights_row = QHBoxLayout()
        weights_row.setSpacing(6)
        self.weights_edit = QLineEdit()
        self.weights_edit.setPlaceholderText("best.pt")
        browse = QPushButton("…")
        browse.setObjectName("Ghost")
        browse.setFixedWidth(38)
        browse.clicked.connect(self._browse_weights)
        weights_row.addWidget(self.weights_edit, 1)
        weights_row.addWidget(browse)
        form.addRow("Weights", weights_row)
        card.add_layout(form)
        self.export_button = QPushButton("Export to ONNX")
        self.export_button.setObjectName("Ghost")
        self.export_button.clicked.connect(self._export_existing)
        card.add(self.export_button)
        return card

    def _progress_card(self) -> Card:
        card = Card("Progress", "Training runs in an isolated subprocess")
        row = QHBoxLayout()
        row.setSpacing(12)
        self.epoch_label = QLabel("Idle")
        self.epoch_label.setObjectName("H2")
        self.eta_label = QLabel("")
        self.eta_label.setObjectName("Dim")
        row.addWidget(self.epoch_label)
        row.addStretch(1)
        row.addWidget(self.eta_label)
        card.add_layout(row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        card.add(self.progress)

        metrics = QHBoxLayout()
        metrics.setSpacing(10)
        self.map50 = StatTile("mAP@50", "-")
        self.map5095 = StatTile("mAP@50-95", "-")
        self.loss_tile = StatTile("Loss", "-")
        metrics.addWidget(self.map50)
        metrics.addWidget(self.map5095)
        metrics.addWidget(self.loss_tile)
        card.add_layout(metrics)
        return card

    def _result_card(self) -> Card:
        card = Card("Artifacts")
        self.best_label = KeyValueRow("Best weights", "-")
        self.onnx_label = KeyValueRow("ONNX model", "-")
        movie = KeyValueRow("Classes", "-")
        card.add(self.best_label)
        card.add(self.onnx_label)
        card.add(movie)
        self.classes_row = movie
        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.use_model_button = QPushButton("Use in Live Inference")
        self.use_model_button.setObjectName("Primary")
        self.use_model_button.setEnabled(False)
        self.use_model_button.clicked.connect(self._use_model)
        self.open_model_button = QPushButton("Reveal model")
        self.open_model_button.setObjectName("Ghost")
        self.open_model_button.setEnabled(False)
        self.open_model_button.clicked.connect(self._reveal_model)
        actions.addWidget(self.use_model_button, 1)
        actions.addWidget(self.open_model_button)
        card.add_layout(actions)
        self._model_path = ""
        return card

    # --------------------------------------------------------------- project
    def set_project(self, project: Project | None) -> None:
        self.project = project
        self._refresh_stats()
        if project is not None:
            default_weights = project.models_dir / "best.pt"
            if default_weights.exists() and not self.weights_edit.text():
                self.weights_edit.setText(str(default_weights))
        self._set_running(False)

    def _refresh_stats(self) -> None:
        if self.project is None:
            self.stat_images.set_value("0")
            self.stat_labeled.set_value("0")
            self.stat_boxes.set_value("0")
            self.dataset_info.setText("Open a project to prepare a dataset.")
            self.classes_row.set("-")
            return
        stats = self.project.stats()
        self.stat_images.set_value(str(stats.total_images))
        self.stat_labeled.set_value(f"{stats.labeled_images}")
        self.stat_boxes.set_value(str(stats.total_boxes))
        self.classes_row.set(", ".join(self.project.classes))
        yaml_path = self.project.dataset_yaml
        self.dataset_yaml_label.set(str(yaml_path) if yaml_path.exists() else "-")
        if stats.labeled_images == 0:
            self.dataset_info.setText("No labeled images yet. Use the Labeling tab first.")
            self.dataset_info.setStyleSheet(f"color: {theme.WARNING};")
        elif self._job is not None:
            return  # keep the live training message on screen
        elif yaml_path.exists():
            self.dataset_info.setText("Dataset prepared. Re-prepare after adding or editing labels.")
            self.dataset_info.setStyleSheet(f"color: {theme.TEXT_MUTED};")
        else:
            self.dataset_info.setText("Dataset not prepared yet. Press “Prepare dataset” before training.")
            self.dataset_info.setStyleSheet(f"color: {theme.TEXT_MUTED};")

    def _refresh_stack_state(self) -> None:
        available, reason = training_available()
        if available:
            self.ready_badge.setText("ULTRALYTICS READY")
            self.ready_badge.setObjectName("PillSuccess")
            self.stack_hint.setText(reason)
            self.stack_hint.setStyleSheet(f"color: {theme.SUCCESS};")
            self.train_button.setEnabled(True)
            self.export_button.setEnabled(True)
        else:
            self.ready_badge.setText("TRAINING STACK MISSING")
            self.ready_badge.setObjectName("PillDanger")
            self.stack_hint.setText(
                reason + "  You can still run inference with an existing .onnx model."
            )
            self.stack_hint.setStyleSheet(f"color: {theme.WARNING};")
            self.train_button.setEnabled(False)
            self.export_button.setEnabled(False)
        self.ready_badge.style().unpolish(self.ready_badge)
        self.ready_badge.style().polish(self.ready_badge)

    # ------------------------------------------------------------------ dataset
    def _prepare_dataset(self) -> DatasetSummary | None:
        if self.project is None:
            QMessageBox.information(self, "No project", "Create or open a project first.")
            return None
        try:
            summary = self.project.prepare_dataset(self.split_spin.value(), seed=42)
        except ProjectError as exc:
            QMessageBox.warning(self, "Cannot prepare dataset", str(exc))
            return None
        self._data_yaml = str(summary.yaml_path)
        self.dataset_yaml_label.set(self._data_yaml)
        self.dataset_info.setText(
            f"Train {summary.train_images} images  •  Val {summary.val_images} images  •  "
            f"{summary.total_boxes} boxes across {len(summary.classes)} classes."
        )
        self.dataset_info.setStyleSheet(f"color: {theme.SUCCESS};")
        self.log.log(f"Dataset prepared: {summary.yaml_path}")
        self.config.auto_split_ratio = self.split_spin.value()
        self.datasetPrepared.emit(summary)
        return summary

    # ---------------------------------------------------------------- training
    def _start_training(self) -> None:
        if self._job is not None:
            return
        if self.project is None:
            QMessageBox.information(self, "No project", "Create or open a project first.")
            return
        available, reason = training_available()
        if not available:
            QMessageBox.warning(self, "Training not available", reason)
            return
        summary = self._prepare_dataset()
        if summary is None:
            return
        if not self.project.classes:
            QMessageBox.warning(self, "No classes", "Add at least one class before training.")
            return
        run_name = datetime.now().strftime("train_%Y%m%d_%H%M%S")
        config = TrainingConfig(
            data_yaml=str(summary.yaml_path),
            base_model=self.base_combo.currentText().strip() or "yolov8n.pt",
            epochs=self.epochs_spin.value(),
            imgsz=int(self.imgsz_combo.currentText()),
            batch=self.batch_spin.value(),
            device=self.device_combo.currentText().strip() or "auto",
            run_name=run_name,
            output_dir=str(self.project.runs_dir),
            export_onnx=self.export_check.isChecked(),
        )
        self.config.last_training_base = config.base_model
        self._last_best = ""
        self._start_job(config)
        self.log.log(
            f"Starting training: {config.base_model}, {config.epochs} epochs, imgsz {config.imgsz}, batch {config.batch}"
        )

    def _start_job(self, config: TrainingConfig) -> None:
        self.progress.setRange(0, 0)  # busy until first epoch arrives
        self.progress.setValue(0)
        self._suppress_finish = False
        self.epoch_label.setStyleSheet("")
        self.epoch_label.setText("Starting…")
        self.eta_label.setText("")
        self.map50.set_value("-")
        self.map5095.set_value("-")
        self.loss_tile.set_value("-")
        self._set_running(True)

        job = TrainingJob(
            config,
            on_event=lambda event: self._bridge.event.emit(event),
            on_log=lambda line: self._bridge.log.emit(line),
            on_finished=lambda result: self._bridge.finished.emit(result),
        )
        self._job = job
        try:
            job.start()
        except (OSError, RuntimeError) as exc:
            self._job = None
            self._set_running(False)
            self.progress.setRange(0, 100)
            QMessageBox.critical(self, "Cannot start worker", str(exc))

    def _set_running(self, running: bool) -> None:
        self.train_button.setEnabled(not running and training_available()[0])
        self.export_button.setEnabled(not running and training_available()[0])
        self.prepare_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        self.base_combo.setEnabled(not running)
        self.epochs_spin.setEnabled(not running)
        self.imgsz_combo.setEnabled(not running)
        self.batch_spin.setEnabled(not running)

    def _cancel(self) -> None:
        if self._job is not None:
            self._job.stop()
            self.cancel_button.setEnabled(False)
            self.epoch_label.setText("Cancelling…")

    def _on_event(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "status":
            message = str(event.get("message", ""))
            self._on_log(message)
            if "Training started" in message:
                self.epoch_label.setText("Training…")
        elif kind == "warning":
            self._on_log("WARNING: " + str(event.get("message", "")))
        elif kind == "epoch":
            epoch = int(event.get("epoch", 0))
            total = int(event.get("epochs", 0)) or self.epochs_spin.value()
            self.progress.setRange(0, total)
            self.progress.setValue(epoch)
            self.epoch_label.setText(f"Epoch {epoch} / {total}")
            metrics = event.get("metrics") or {}
            map50 = next((v for k, v in metrics.items() if "mAP50(" in k), None)
            map5095 = next((v for k, v in metrics.items() if "mAP50-95(" in k), None)
            if map50 is not None:
                self.map50.set_value(f"{float(map50):.3f}")
            if map5095 is not None:
                self.map5095.set_value(f"{float(map5095):.3f}")
            loss = event.get("loss")
            if loss is not None:
                self.loss_tile.set_value(f"{float(loss):.3f}")
            summary = "  ".join(f"{k}={v:.3f}" for k, v in list(metrics.items())[:3])
            self._on_log(f"Epoch {epoch}/{total}  {summary}".strip())
        elif kind == "error":
            self._on_log("ERROR: " + str(event.get("message", "Unknown error")))

    def _on_log(self, line: str) -> None:
        self.log.log(line)

    def _on_finished(self, result: TrainingResult) -> None:
        self._job = None
        self._set_running(False)
        if self._suppress_finish:
            # The user switched projects and cancelled this job on purpose.
            self._suppress_finish = False
            self.progress.setRange(0, 100)
            self.progress.setValue(0)
            return
        self.progress.setRange(0, 100)
        if not result.ok:
            self.progress.setValue(0)
            self.epoch_label.setStyleSheet(f"color: {theme.DANGER};")
            self.epoch_label.setText("Failed")
            self._on_log("FAILED: " + result.message)
            QMessageBox.warning(self, "Training failed", result.message)
            return

        self.progress.setValue(100)
        self.epoch_label.setStyleSheet(f"color: {theme.SUCCESS};")
        self.epoch_label.setText("Complete")
        self._on_log(result.message)
        if result.best_pt:
            self._last_best = result.best_pt
            self.best_label.set(Path(result.best_pt).name)
            self.weights_edit.setText(result.best_pt)
        if result.onnx:
            self._adopt_onnx(result.onnx)
        elif result.best_pt:
            self._on_log("No ONNX exported yet. Use 'Export to ONNX' with the best weights.")
        self._refresh_stats()

    def _adopt_onnx(self, onnx_path: str) -> None:
        path = Path(onnx_path)
        if not path.exists():
            self._on_log(f"ONNX file missing: {onnx_path}")
            return
        target = path
        if self.project is not None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            try:
                target = adopt_export(path, self.project.models_dir, name=f"model_{stamp}.onnx")
                self._on_log(f"Model copied to {target}")
            except OSError as exc:
                self._on_log(f"Could not copy model into project: {exc}")
                target = path
        self._model_path = str(target)
        self.onnx_label.set(target.name)
        self.onnx_label.setToolTip(str(target))
        self.use_model_button.setEnabled(True)
        self.open_model_button.setEnabled(True)
        self.modelReady.emit(str(target))

    def _use_model(self) -> None:
        if self._model_path:
            self.modelReady.emit(self._model_path)

    def _reveal_model(self) -> None:
        if self._model_path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self._model_path).parent)))

    def _open_runs(self) -> None:
        folder = self.project.runs_dir if self.project else None
        if folder is not None and folder.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    # ------------------------------------------------------------------ export
    def _browse_weights(self) -> None:
        start = ""
        if self.project is not None:
            start = str(self.project.runs_dir)
        path, _ = QFileDialog.getOpenFileName(self, "Select weights", start, "PyTorch weights (*.pt)")
        if path:
            self.weights_edit.setText(path)

    def _export_existing(self) -> None:
        if self._job is not None:
            return
        available, reason = training_available()
        if not available:
            QMessageBox.warning(self, "Export not available", reason)
            return
        weights = self.weights_edit.text().strip()
        if not weights or not Path(weights).exists():
            QMessageBox.warning(self, "Weights missing", "Choose an existing .pt checkpoint first.")
            return
        default_name = "model.onnx"
        start_dir = str(self.project.models_dir) if self.project else str(Path(weights).parent)
        destination, _ = QFileDialog.getSaveFileName(
            self, "Save ONNX model", str(Path(start_dir) / default_name), "ONNX model (*.onnx)"
        )
        if not destination:
            return
        if not destination.lower().endswith(".onnx"):
            destination += ".onnx"
        config = TrainingConfig(
            data_yaml="",
            base_model=weights,
            weights=weights,
            export_only=True,
            export_path=destination,
            imgsz=int(self.imgsz_combo.currentText()),
        )
        self._start_job(config)
        self._on_log(f"Exporting {Path(weights).name} → {destination}")

    # ------------------------------------------------------------------ public
    @property
    def is_busy(self) -> bool:
        return self._job is not None and self._job.is_running

    def cancel_job(self) -> None:
        """Stop a running job without reporting it as a failure."""
        job = self._job
        if job is None:
            return
        self._suppress_finish = True
        job.stop()
        self._job = None
        self._set_running(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.epoch_label.setStyleSheet("")
        self.epoch_label.setText("Cancelled")
        self._on_log("Job cancelled because the project changed.")

    def refresh(self) -> None:
        """Reload dataset statistics after labeling/capture changes."""
        self._refresh_stats()

    def flush(self) -> None:
        """Persist lightweight UI settings when the studio closes."""
        self.config.auto_split_ratio = self.split_spin.value()
        self.config.last_training_base = self.base_combo.currentText().strip() or "yolov8n.pt"

