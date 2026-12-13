"""Live inference + narration tab."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSlider,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..core.config import AppConfig
from ..core.labels import class_color
from ..core.project import Project
from ..inference.detector import ModelError, OnnxDetector
from ..narration.narrator import (
    NarrationEngine,
    NarrationSettings,
    NullSpeaker,
    create_speaker,
)
from ..streaming.sources import FolderSource, FrameSource, MjpegSource, WebcamSource
from . import theme
from .inference_worker import InferenceWorker
from .widgets import Card, KeyValueRow, LogConsole, VideoView, badge, scroll_column

log = logging.getLogger(__name__)


def _dot(color: str, size: int = 9) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(color))
    painter.drawEllipse(0, 0, size, size)
    painter.end()
    return QIcon(pixmap)


class InferenceTab(QWidget):
    narrationSpoken = Signal(str)

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self.project: Project | None = None
        self.detector: OnnxDetector | None = None
        self.source: FrameSource | None = None
        self.worker: InferenceWorker | None = None
        self._last_detections = []
        self._class_names: list[str] = []
        self._auto_load_done = False

        settings = NarrationSettings(
            enabled=config.narration_enabled,
            cooldown=config.narration_cooldown,
            min_interval=config.narration_min_interval,
            mode=config.narration_mode,
        )
        speaker, resolved, message = create_speaker(
            config.tts_engine, config.piper_model_path
        )
        self._tts_available = not isinstance(speaker, NullSpeaker)
        self._tts_message = message
        self._tts_engine_resolved = resolved
        self.narration = NarrationEngine(
            speaker=speaker, settings=settings, on_spoken=self.narrationSpoken.emit
        )
        self.narrationSpoken.connect(self._on_spoken)

        self._build_ui()
        self._apply_config()

        self._preview_timer = QTimer(self)
        self._preview_timer.setInterval(33)
        self._preview_timer.timeout.connect(self._refresh_preview)
        self._preview_timer.start()

    # ------------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(14)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        title = QLabel("Live Inference & Narration")
        title.setObjectName("H1")
        subtitle = QLabel("Run your ONNX model on the live stream and hear what the camera sees.")
        subtitle.setObjectName("Muted")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        header.addLayout(titles)
        header.addStretch(1)
        self.run_badge = badge("IDLE")
        header.addWidget(self.run_badge, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(14)

        left = QVBoxLayout()
        left.setSpacing(14)
        left.addWidget(self._model_card())
        left.addWidget(self._source_card())
        left.addWidget(self._runtime_card())
        left.addStretch(1)
        left_widget = QWidget()
        left_widget.setLayout(left)
        body.addWidget(scroll_column(left_widget, 352))

        center = Card("Live view")
        self.video = VideoView(min_size=QSize(480, 300))
        self.video.set_placeholder(
            "No model running",
            "Load an ONNX model, choose a source, then press Start inference.",
            "◈",
        )
        center.add(self.video, 1)
        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.source_status = QLabel("Source idle")
        self.source_status.setObjectName("Muted")
        footer.addWidget(self.source_status)
        footer.addStretch(1)
        self.fps_badge = badge("- fps")
        self.latency_badge = badge("- ms")
        self.detection_badge = badge("0 objects")
        footer.addWidget(self.fps_badge)
        footer.addWidget(self.latency_badge)
        footer.addWidget(self.detection_badge)
        center.add_layout(footer)
        body.addWidget(center, 1)

        right = QVBoxLayout()
        right.setSpacing(14)
        right.setContentsMargins(0, 0, 0, 0)
        detections_card = Card("Objects in view")
        self.detection_list = QListWidget()
        self.detection_list.setIconSize(QSize(9, 9))
        self.detection_list.setMinimumHeight(110)
        self.detection_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        detections_card.add(self.detection_list, 1)
        self.detection_empty = QLabel("No detections yet.")
        self.detection_empty.setObjectName("Dim")
        detections_card.add(self.detection_empty)

        right_splitter = QSplitter(Qt.Orientation.Vertical)
        right_splitter.setChildrenCollapsible(False)
        right_splitter.addWidget(detections_card)
        right_splitter.addWidget(self._narration_card())
        right_splitter.setStretchFactor(0, 1)
        right_splitter.setStretchFactor(1, 1)
        right_splitter.setSizes([280, 440])
        right.addWidget(right_splitter, 1)
        right_widget = QWidget()
        right_widget.setLayout(right)
        right_widget.setFixedWidth(322)
        body.addWidget(right_widget)
        root.addLayout(body, 1)

    def _model_card(self) -> Card:
        card = Card("ONNX model", "Exported from the Training tab or any YOLO ONNX export")
        row = QHBoxLayout()
        row.setSpacing(6)
        self.model_edit = QLineEdit()
        self.model_edit.setPlaceholderText("path/to/model.onnx")
        self.model_edit.setObjectName("Mono")
        browse = QPushButton("…")
        browse.setObjectName("Ghost")
        browse.setFixedWidth(38)
        browse.clicked.connect(self._browse_model)
        row.addWidget(self.model_edit, 1)
        row.addWidget(browse)
        card.add_layout(row)
        self.load_button = QPushButton("Load model")
        self.load_button.setObjectName("Primary")
        self.load_button.clicked.connect(self._load_model)
        card.add(self.load_button)
        self.model_input = KeyValueRow("Input", "-")
        self.model_classes = KeyValueRow("Classes", "-")
        self.model_runtime = KeyValueRow("Runtime", "-")
        card.add(self.model_input)
        card.add(self.model_classes)
        card.add(self.model_runtime)
        self.model_error = QLabel("")
        self.model_error.setObjectName("Danger")
        self.model_error.setWordWrap(True)
        self.model_error.setVisible(False)
        card.add(self.model_error)
        return card

    def _source_card(self) -> Card:
        card = Card("Video source")
        self.source_combo = QComboBox()
        self.source_combo.addItem("Android IP camera (MJPEG)", "android")
        self.source_combo.addItem("Webcam / capture card", "webcam")
        self.source_combo.addItem("Image folder replay", "folder")
        self.source_combo.currentIndexChanged.connect(self._on_source_kind)
        card.add(self.source_combo)

        self.source_stack = QStackedWidget()
        self.source_stack.setMinimumHeight(82)
        android_page = QWidget()
        al = QVBoxLayout(android_page)
        al.setContentsMargins(0, 0, 0, 0)
        al.setSpacing(4)
        self.url_edit = QLineEdit()
        self.url_edit.setObjectName("Mono")
        self.url_edit.setPlaceholderText("http://192.168.1.10:8080/stream")
        self.url_edit.editingFinished.connect(self._persist_source)
        al.addWidget(self.url_edit)
        hint = QLabel("Use the URL shown in the Android app. MJPEG over HTTP.")
        hint.setObjectName("Dim")
        hint.setWordWrap(True)
        al.addWidget(hint)
        self.source_stack.addWidget(android_page)

        webcam_page = QWidget()
        wl = QHBoxLayout(webcam_page)
        wl.setContentsMargins(0, 0, 0, 0)
        self.webcam_spin = QComboBox()
        self.webcam_spin.setEditable(True)
        self.webcam_spin.addItems(["0", "1", "2"])
        wl.addWidget(QLabel("Device"))
        wl.addWidget(self.webcam_spin, 1)
        self.source_stack.addWidget(webcam_page)

        folder_page = QWidget()
        fl = QHBoxLayout(folder_page)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.setSpacing(6)
        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText("Image folder")
        self.folder_edit.editingFinished.connect(self._persist_source)
        pick = QPushButton("…")
        pick.setObjectName("Ghost")
        pick.setFixedWidth(38)
        pick.clicked.connect(self._browse_inference_folder)
        fl.addWidget(self.folder_edit, 1)
        fl.addWidget(pick)
        self.source_stack.addWidget(folder_page)
        card.add(self.source_stack)

        self.start_button = QPushButton("Start inference")
        self.start_button.setObjectName("Primary")
        self.start_button.setMinimumHeight(36)
        self.start_button.clicked.connect(self._toggle_inference)
        self.start_button.setEnabled(False)
        card.add(self.start_button)
        self.source_row = KeyValueRow("Source", "Idle")
        card.add(self.source_row)
        return card

    def _runtime_card(self) -> Card:
        card = Card("Runtime")
        form = QFormLayout()
        form.setSpacing(9)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        conf_row = QWidget()
        conf_layout = QHBoxLayout(conf_row)
        conf_layout.setContentsMargins(0, 0, 0, 0)
        conf_layout.setSpacing(8)
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setRange(5, 95)
        self.conf_slider.valueChanged.connect(self._on_confidence)
        self.conf_value = QLabel("35%")
        self.conf_value.setObjectName("Mono")
        self.conf_value.setFixedWidth(36)
        conf_layout.addWidget(self.conf_slider, 1)
        conf_layout.addWidget(self.conf_value)
        form.addRow("Confidence", conf_row)

        iou_row = QWidget()
        iou_layout = QHBoxLayout(iou_row)
        iou_layout.setContentsMargins(0, 0, 0, 0)
        iou_layout.setSpacing(8)
        self.iou_slider = QSlider(Qt.Orientation.Horizontal)
        self.iou_slider.setRange(10, 90)
        self.iou_slider.valueChanged.connect(self._on_iou)
        self.iou_value = QLabel("45%")
        self.iou_value.setObjectName("Mono")
        self.iou_value.setFixedWidth(36)
        iou_layout.addWidget(self.iou_slider, 1)
        iou_layout.addWidget(self.iou_value)
        form.addRow("NMS IoU", iou_row)

        self.fps_spin = QDoubleSpinBox()
        self.fps_spin.setRange(1.0, 30.0)
        self.fps_spin.setSingleStep(1.0)
        self.fps_spin.setSuffix(" fps")
        self.fps_spin.valueChanged.connect(self._on_fps)
        form.addRow("Max inference", self.fps_spin)
        card.add_layout(form)
        return card

    def _narration_card(self) -> Card:
        card = Card("Narration", "Debounced text-to-speech")
        self.narration_check = QCheckBox("Spoken narration")
        self.narration_check.setChecked(self.narration.settings.enabled)
        self.narration_check.toggled.connect(self._set_narration_enabled)
        card.add(self.narration_check)

        form = QFormLayout()
        form.setSpacing(8)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self.tts_engine_combo = QComboBox()
        self.tts_engine_combo.addItem("Auto (recommended)", "auto")
        self.tts_engine_combo.addItem("Piper local model (offline)", "piper")
        self.tts_engine_combo.addItem("Windows SAPI (pyttsx3)", "windows")
        self.tts_engine_combo.currentIndexChanged.connect(self._on_tts_engine_changed)
        form.addRow("Engine", self.tts_engine_combo)

        self.piper_model_edit = QLineEdit()
        self.piper_model_edit.setPlaceholderText("Path to Piper .onnx voice model")
        self.piper_model_edit.editingFinished.connect(self._on_piper_model_changed)
        browse_piper = QPushButton("Browse")
        browse_piper.setObjectName("Ghost")
        browse_piper.clicked.connect(self._pick_piper_model)
        piper_row = QHBoxLayout()
        piper_row.setSpacing(8)
        piper_row.addWidget(self.piper_model_edit, 1)
        piper_row.addWidget(browse_piper)
        form.addRow("Piper model", piper_row)

        piper_actions = QHBoxLayout()
        piper_actions.setSpacing(8)
        self.download_voice_button = QPushButton("Download small English voice")
        self.download_voice_button.setObjectName("Ghost")
        self.download_voice_button.clicked.connect(self._download_piper_voice)
        piper_actions.addWidget(self.download_voice_button)
        piper_actions.addStretch(1)
        form.addRow("", piper_actions)

        self.cooldown_spin = QDoubleSpinBox()
        self.cooldown_spin.setRange(0.5, 60.0)
        self.cooldown_spin.setSingleStep(0.5)
        self.cooldown_spin.setSuffix(" s")
        self.cooldown_spin.valueChanged.connect(self._on_narration_settings)
        form.addRow("Label cooldown", self.cooldown_spin)
        self.min_interval_spin = QDoubleSpinBox()
        self.min_interval_spin.setRange(0.5, 60.0)
        self.min_interval_spin.setSingleStep(0.5)
        self.min_interval_spin.setSuffix(" s")
        self.min_interval_spin.valueChanged.connect(self._on_narration_settings)
        form.addRow("Min interval", self.min_interval_spin)
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Scene description", "scene")
        self.mode_combo.addItem("Label names", "labels")
        self.mode_combo.currentIndexChanged.connect(self._on_narration_settings)
        form.addRow("Phrase mode", self.mode_combo)
        card.add_layout(form)

        controls = QHBoxLayout()
        controls.setSpacing(8)
        self.mute_button = QPushButton("Mute")
        self.mute_button.setObjectName("Ghost")
        self.mute_button.clicked.connect(self._toggle_mute)
        test_button = QPushButton("Test voice")
        test_button.setObjectName("Ghost")
        test_button.clicked.connect(self._test_voice)
        controls.addWidget(self.mute_button)
        controls.addWidget(test_button)
        card.add_layout(controls)

        self.tts_hint = QLabel("")
        self.tts_hint.setObjectName("Dim")
        self.tts_hint.setWordWrap(True)
        card.add(self.tts_hint)

        self.narration_log = LogConsole(timestamps=True)
        self.narration_log.setMaximumHeight(150)
        card.add(self.narration_log, 1)
        return card

    # ------------------------------------------------------------------ config
    def _apply_config(self) -> None:
        self.model_edit.setText(self.config.model_path)
        self.model_edit.setCursorPosition(0)
        self.url_edit.setText(self.config.stream_url)
        self.url_edit.setCursorPosition(0)
        self.folder_edit.setText(self.config.image_folder)
        self.folder_edit.setCursorPosition(0)
        self.webcam_spin.setCurrentText(str(self.config.webcam_index))
        index = self.source_combo.findData(self.config.source_kind)
        self.source_combo.setCurrentIndex(index if index >= 0 else 0)
        self.source_stack.setCurrentIndex(max(0, index))
        self.conf_slider.setValue(int(round(self.config.confidence * 100)))
        self.iou_slider.setValue(int(round(self.config.iou_threshold * 100)))
        self.fps_spin.setValue(self.config.inference_fps)
        self.cooldown_spin.setValue(self.config.narration_cooldown)
        self.min_interval_spin.setValue(self.config.narration_min_interval)
        mode_index = self.mode_combo.findData(self.config.narration_mode)
        self.mode_combo.setCurrentIndex(max(0, mode_index))
        engine_index = self.tts_engine_combo.findData(self.config.tts_engine)
        self.tts_engine_combo.setCurrentIndex(max(0, engine_index))
        self.piper_model_edit.setText(self.config.piper_model_path)
        self.piper_model_edit.setCursorPosition(0)
        self._update_mute_button()
        self._refresh_tts_status()

    def _persist_source(self) -> None:
        self.config.stream_url = self.url_edit.text().strip()
        self.config.image_folder = self.folder_edit.text().strip()
        try:
            self.config.webcam_index = int(self.webcam_spin.currentText())
        except ValueError:
            self.config.webcam_index = 0

    def _browse_inference_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose image folder", self.folder_edit.text())
        if folder:
            self.folder_edit.setText(folder)
            self._persist_source()

    def _on_source_kind(self, index: int) -> None:
        self.source_stack.setCurrentIndex(index)
        self.config.source_kind = str(self.source_combo.currentData())
        self._persist_source()

    # ------------------------------------------------------------------ model
    def _browse_model(self) -> None:
        start = self.config.model_path or (str(self.project.models_dir) if self.project else "")
        path, _ = QFileDialog.getOpenFileName(self, "Select ONNX model", start, "ONNX model (*.onnx)")
        if path:
            self.model_edit.setText(path)
            self._load_model()

    def _load_model(self) -> bool:
        if self._is_running():
            QMessageBox.information(self, "Inference running", "Stop inference before loading another model.")
            return False
        path = self.model_edit.text().strip()
        if not path:
            QMessageBox.information(self, "No model", "Choose an .onnx model file first.")
            return False
        path = str(Path(path).expanduser().resolve())
        self.model_edit.setText(path)
        self.model_edit.setCursorPosition(0)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            detector = OnnxDetector(path, class_names=self.project.classes if self.project else None)
            detector.warmup()
        except ModelError as exc:
            self._show_model_error(str(exc))
            return False
        finally:
            QApplication.restoreOverrideCursor()

        self.detector = detector
        self._class_names = list(detector.class_names)
        info = detector.info
        self.model_error.setVisible(False)
        self.model_input.set(f"{info.input_size[1]} × {info.input_size[0]}  ({info.outputs} output)")
        class_text = ", ".join(info.classes[:5]) + ("…" if len(info.classes) > 5 else "")
        self.model_classes.set(f"{len(info.classes)}  ·  {class_text}")
        self.model_runtime.set(
            "CPU" if "CPUExecutionProvider" in info.providers else info.providers[0].replace("ExecutionProvider", "")
        )
        self.config.model_path = str(path)
        self.start_button.setEnabled(True)
        self.video.set_placeholder("Ready", f"{Path(path).name} loaded. Choose a source and press Start.", "◈")
        log.info("Loaded ONNX model %s", path)
        return True

    def _show_model_error(self, message: str) -> None:
        self.model_error.setText(message)
        self.model_error.setVisible(True)
        self.video.set_status("Model error", "error")
        log.warning(message)

    def set_model(self, path: str) -> None:
        self.model_edit.setText(path)
        self.model_edit.setCursorPosition(0)
        self.model_error.setVisible(False)
        if not self._is_running():
            self._load_model()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if not self._auto_load_done and self.config.model_path and Path(self.config.model_path).exists():
            self._auto_load_done = True
            self.model_edit.setText(self.config.model_path)
            self._load_model()

    # ------------------------------------------------------------------ source
    def _build_source(self) -> FrameSource | None:
        self._persist_source()
        kind = str(self.source_combo.currentData())
        try:
            if kind == "android":
                url = self.url_edit.text().strip()
                if not url.startswith(("http://", "https://")):
                    raise ValueError("Enter a full MJPEG URL, e.g. http://192.168.1.10:8080/stream")
                return MjpegSource(url)
            if kind == "webcam":
                try:
                    index = int(self.webcam_spin.currentText())
                except ValueError:
                    index = 0
                return WebcamSource(index)
            folder = self.folder_edit.text().strip()
            if not folder:
                raise ValueError("Choose an image folder to replay.")
            return FolderSource(folder, fps=4.0)
        except (ValueError, RuntimeError, OSError) as exc:
            self._show_model_error(str(exc))
            return None

    # --------------------------------------------------------------- runtime
    def _on_confidence(self, value: int) -> None:
        self.conf_value.setText(f"{value}%")
        self.config.confidence = value / 100.0
        if self.worker:
            self.worker.confidence = self.config.confidence

    def _on_iou(self, value: int) -> None:
        self.iou_value.setText(f"{value}%")
        self.config.iou_threshold = value / 100.0
        if self.worker:
            self.worker.iou_threshold = self.config.iou_threshold

    def _on_fps(self, value: float) -> None:
        self.config.inference_fps = float(value)
        if self.worker:
            self.worker.target_fps = max(0.5, float(value))

    def _on_narration_settings(self) -> None:
        self.narration.settings.cooldown = float(self.cooldown_spin.value())
        self.narration.settings.min_interval = float(self.min_interval_spin.value())
        self.narration.settings.mode = str(self.mode_combo.currentData() or "scene")
        self.config.narration_cooldown = self.narration.settings.cooldown
        self.config.narration_min_interval = self.narration.settings.min_interval
        self.config.narration_mode = self.narration.settings.mode
        self.config.save()

    def _on_tts_engine_changed(self) -> None:
        self.config.tts_engine = str(self.tts_engine_combo.currentData() or "auto")
        self.config.save()
        self._rebuild_speaker()

    def _on_piper_model_changed(self) -> None:
        self.config.piper_model_path = self.piper_model_edit.text().strip()
        self.config.save()
        if str(self.tts_engine_combo.currentData() or "auto") in ("auto", "piper"):
            self._rebuild_speaker()

    def _pick_piper_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose Piper voice model",
            self.piper_model_edit.text().strip() or str(Path.home()),
            "Piper voice model (*.onnx);;All files (*)",
        )
        if not path:
            return
        self.piper_model_edit.setText(path)
        self.piper_model_edit.setCursorPosition(0)
        self.config.piper_model_path = path
        self.config.save()
        if str(self.tts_engine_combo.currentData() or "auto") != "windows":
            self.tts_engine_combo.setCurrentIndex(max(0, self.tts_engine_combo.findData("piper")))
            self.config.tts_engine = "piper"
            self.config.save()
        self._rebuild_speaker()

    def _rebuild_speaker(self) -> None:
        old = self.narration.speaker
        try:
            old.stop()
            old.shutdown()
        except Exception:
            pass
        speaker, resolved, message = create_speaker(
            self.config.tts_engine, self.config.piper_model_path
        )
        self._tts_available = not isinstance(speaker, NullSpeaker)
        self._tts_message = message
        self._tts_engine_resolved = resolved
        self.narration.speaker = speaker
        self.narration_check.setEnabled(True)
        self._refresh_tts_status()
        if self._tts_available:
            self.narration_log.log(f"TTS engine: {resolved}")

    def _download_piper_voice(self) -> None:
        """Download a small English Piper voice into %APPDATA%/VisionStudio/voices."""
        try:
            import requests  # type: ignore[import-not-found]
        except Exception:
            QMessageBox.warning(
                self,
                "Download unavailable",
                "The 'requests' package is required to download a voice model.",
            )
            return

        from ..core.config import config_dir

        voices_dir = config_dir() / "voices" / "en_US-amy-low"
        voices_dir.mkdir(parents=True, exist_ok=True)
        base = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/amy/low"
        files = ["en_US-amy-low.onnx", "en_US-amy-low.onnx.json"]
        self.download_voice_button.setEnabled(False)
        self.download_voice_button.setText("Downloading...")
        self.tts_hint.setText("Downloading Piper voice model (first time only)...")
        self.tts_hint.setStyleSheet(f"color: {theme.TEXT_DIM};")
        QApplication.processEvents()

        try:
            for name in files:
                dest = voices_dir / name
                if dest.exists() and dest.stat().st_size > 0:
                    continue
                url = f"{base}/{name}"
                with requests.get(url, stream=True, timeout=60) as resp:
                    resp.raise_for_status()
                    tmp = dest.with_suffix(dest.suffix + ".part")
                    with tmp.open("wb") as f:
                        for chunk in resp.iter_content(chunk_size=1024 * 256):
                            if chunk:
                                f.write(chunk)
                    tmp.replace(dest)
            model_path = voices_dir / "en_US-amy-low.onnx"
            self.piper_model_edit.setText(str(model_path))
            self.piper_model_edit.setCursorPosition(0)
            self.config.piper_model_path = str(model_path)
            self.config.tts_engine = "piper"
            idx = self.tts_engine_combo.findData("piper")
            if idx >= 0:
                self.tts_engine_combo.blockSignals(True)
                self.tts_engine_combo.setCurrentIndex(idx)
                self.tts_engine_combo.blockSignals(False)
            self.config.save()
            self.narration_log.log(f"Downloaded Piper voice: {model_path}")
            self._rebuild_speaker()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Download failed", f"Could not download voice model:\n{exc}")
            self.tts_hint.setText(f"Voice download failed: {exc}")
            self.tts_hint.setStyleSheet(f"color: {theme.DANGER};")
        finally:
            self.download_voice_button.setEnabled(True)
            self.download_voice_button.setText("Download small English voice")

    def _set_narration_enabled(self, enabled: bool) -> None:
        self.narration.set_enabled(enabled)
        self.config.narration_enabled = enabled
        self._update_mute_button()

    def _toggle_mute(self) -> None:
        self.narration_check.setChecked(not self.narration_check.isChecked())

    def _update_mute_button(self) -> None:
        enabled = self.narration.enabled and self._tts_available
        self.mute_button.setText("Mute" if enabled else "Unmute")
        self.mute_button.setObjectName("Ghost" if enabled else "Primary")
        self.mute_button.style().unpolish(self.mute_button)
        self.mute_button.style().polish(self.mute_button)

    def _test_voice(self) -> None:
        if not self._tts_available:
            QMessageBox.information(
                self,
                "No voice engine",
                "No local TTS is ready.\n\n"
                "Recommended: click 'Download small English voice' (Piper, offline),\n"
                "or install pyttsx3 for Windows SAPI.",
            )
            return
        # Clear a previous runtime error so a retry can work.
        if hasattr(self.narration.speaker, "error"):
            self.narration.speaker.error = None
        self.narration.speaker.speak("Vision Studio narration is ready.")
        self.narration_log.log("Test voice queued")
        QTimer.singleShot(1500, self._refresh_tts_status)

    def _on_spoken(self, text: str) -> None:
        self.narration_log.log(text)
        self._refresh_tts_status()

    def _refresh_tts_status(self) -> None:
        error = getattr(self.narration.speaker, "error", None)
        if isinstance(self.narration.speaker, NullSpeaker) or not self._tts_available:
            msg = error or getattr(self, "_tts_message", "No local TTS available.")
            self.tts_hint.setText(msg)
            self.tts_hint.setStyleSheet(f"color: {theme.DANGER};")
            return
        if error:
            self.tts_hint.setText(error)
            self.tts_hint.setStyleSheet(f"color: {theme.DANGER};")
            return
        msg = getattr(self, "_tts_message", "Speech is queued off the video thread.")
        self.tts_hint.setText(msg)
        self.tts_hint.setStyleSheet("")

    # --------------------------------------------------------------- lifecycle
    def _is_running(self) -> bool:
        return bool(self.worker and self.worker.isRunning())

    def _toggle_inference(self) -> None:
        if self._is_running():
            self.stop_inference()
        else:
            self.start_inference()

    def start_inference(self) -> None:
        if self._is_running():
            return
        if self.detector is None and not self._load_model():
            return
        source = self._build_source()
        if source is None:
            return
        self._on_narration_settings()
        self.narration.reset()
        self.narration.set_enabled(self.narration_check.isChecked())
        try:
            source.start()
        except (RuntimeError, OSError) as exc:
            source.stop()
            self._show_model_error(str(exc))
            return
        self.source = source
        self.worker = InferenceWorker(
            source=source,
            detector=self.detector,
            narration=self.narration,
            confidence=self.config.confidence,
            iou_threshold=self.config.iou_threshold,
            target_fps=self.config.inference_fps,
        )
        self.worker.resultReady.connect(self._on_result)
        self.worker.statsReady.connect(self._on_stats)
        self.worker.error.connect(self._on_worker_error)
        self.worker.start()

        self.start_button.setText("Stop inference")
        self.start_button.setObjectName("Danger")
        self.start_button.style().unpolish(self.start_button)
        self.start_button.style().polish(self.start_button)
        self.load_button.setEnabled(False)
        self.model_edit.setEnabled(False)
        self.run_badge.setText("LIVE")
        self.run_badge.setObjectName("PillSuccess")
        self.run_badge.style().unpolish(self.run_badge)
        self.run_badge.style().polish(self.run_badge)
        self.video.set_placeholder("Connecting…", "Waiting for frames from the source.")
        self.detection_list.clear()
        self._last_detections = []
        log.info("Inference started")

    def stop_inference(self) -> None:
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.stop()
            worker.wait(3000)
        source, self.source = self.source, None
        if source is not None:
            source.stop()
        self.start_button.setText("Start inference")
        self.start_button.setObjectName("Primary")
        self.start_button.style().unpolish(self.start_button)
        self.start_button.style().polish(self.start_button)
        self.load_button.setEnabled(True)
        self.model_edit.setEnabled(True)
        self.run_badge.setText("IDLE")
        self.run_badge.setObjectName("Badge")
        self.run_badge.style().unpolish(self.run_badge)
        self.run_badge.style().polish(self.run_badge)
        self.video.set_status("Stopped", "muted")
        self.video.set_detections([], [])
        self.source_row.set("Idle")
        self.source_status.setText("Source idle")
        self.narration.speaker.stop()
        log.info("Inference stopped")

    def _on_worker_error(self, message: str) -> None:
        self._show_model_error(message)
        self.stop_inference()

    # ------------------------------------------------------------------ frames
    def _refresh_preview(self) -> None:
        source = self.source
        if source is None:
            return
        status = source.status()
        self.source_status.setText(status.message)
        self.source_row.set(status.message, theme.SUCCESS if status.connected else theme.WARNING)
        packet = source.latest()
        if packet is not None:
            self.video.set_frame(packet.image)
            self.video.set_detections(self._last_detections, self._class_names)
        elif status.connected is False:
            self.video.set_status(status.message or "Waiting…", "warn")

    def _on_result(self, packet, detections) -> None:
        self._last_detections = detections
        self.video.set_frame(packet.image)
        self.video.set_detections(detections, self._class_names)
        if self.source is not None:
            status = self.source.status()
            self.video.set_status(
                f"LIVE · {status.width}×{status.height}" if status.connected else "Live",
                "live" if status.connected else "warn",
            )
        self._refresh_detection_list(detections)

    def _on_stats(self, fps: float, latency: float) -> None:
        self.fps_badge.setText(f"{fps:.1f} fps")
        self.latency_badge.setText(f"{latency:.0f} ms")

    def _refresh_detection_list(self, detections) -> None:
        self.detection_list.clear()
        for detection in sorted(detections, key=lambda d: d.confidence, reverse=True)[:40]:
            name = (
                self._class_names[detection.label_id]
                if 0 <= detection.label_id < len(self._class_names)
                else f"class {detection.label_id}"
            )
            item = QListWidgetItem(
                f"{name}    {detection.confidence:.0%}    {int(detection.width)}×{int(detection.height)}"
            )
            item.setIcon(_dot(class_color(detection.label_id), 9))
            self.detection_list.addItem(item)
        self.detection_badge.setText(f"{len(detections)} object{'s' if len(detections) != 1 else ''}")
        self.detection_empty.setVisible(not detections)

    # ---------------------------------------------------------------- project
    def set_project(self, project: Project | None) -> None:
        was_running = self._is_running()
        if was_running:
            self.stop_inference()
        self.project = project
        if self.detector is not None and project is not None:
            # Class names may have changed; offer a reload on next start.
            self.model_classes.set(f"{len(self.detector.class_names)}  ·  (reload to pick up project classes)")

    def shutdown(self) -> None:
        self.stop_inference()
        self.narration.shutdown()

    def flush(self) -> None:
        self.config.model_path = self.model_edit.text().strip()
        self._persist_source()
