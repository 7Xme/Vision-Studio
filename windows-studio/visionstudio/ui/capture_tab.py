"""Capture & Stream tab: acquire frames from Android, webcam or a folder."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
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
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..core.config import AppConfig
from ..core.project import Project, ProjectError
from ..streaming.sources import FolderSource, FrameSource, MjpegSource, WebcamSource
from . import theme
from .widgets import Card, KeyValueRow, VideoView, badge, divider, scroll_column

log = logging.getLogger(__name__)


class CaptureTab(QWidget):
    projectChanged = Signal()
    imagesAdded = Signal(list)
    openLabelingRequested = Signal()
    openInferenceRequested = Signal()

    KIND_ANDROID = "android"
    KIND_WEBCAM = "webcam"
    KIND_FOLDER = "folder"

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self.project: Project | None = None
        self.source: FrameSource | None = None
        self._last_capture_seq = -1
        self._burst_remaining = 0
        self._burst_stalls = 0
        self._capture_prefix = "frame"
        self._build_ui()

        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(66)
        self._ui_timer.timeout.connect(self._refresh_preview)
        self._ui_timer.start()

        self._auto_timer = QTimer(self)
        self._auto_timer.timeout.connect(self._auto_capture)

        self._burst_timer = QTimer(self)
        self._burst_timer.setInterval(250)
        self._burst_timer.timeout.connect(self._burst_tick)

    # ------------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(14)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        title = QLabel("Capture & Stream")
        title.setObjectName("H1")
        subtitle = QLabel("Connect the Android camera, collect frames into your dataset, or replay a folder.")
        subtitle.setObjectName("Muted")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        header.addLayout(titles)
        header.addStretch(1)
        self.source_badge = badge("Offline", "danger")
        header.addWidget(self.source_badge, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(14)

        video_card = Card("Live feed", alt=False)
        self.video = VideoView()
        self.video.set_placeholder(
            "Waiting for a stream",
            "Start the Android app, then connect using the URL it shows.",
            "◉",
        )
        self.video.clicked.connect(self._capture_current)
        video_card.add(self.video, 1)
        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.stream_info = QLabel("No source connected")
        self.stream_info.setObjectName("Muted")
        footer.addWidget(self.stream_info)
        footer.addStretch(1)
        self.resolution_label = QLabel("-")
        self.resolution_label.setObjectName("Badge")
        self.fps_label = QLabel("- fps")
        self.fps_label.setObjectName("Badge")
        footer.addWidget(self.resolution_label)
        footer.addWidget(self.fps_label)
        video_card.add_layout(footer)
        body.addWidget(video_card, 1)

        side = QVBoxLayout()
        side.setSpacing(14)
        side.setContentsMargins(0, 0, 0, 0)
        side.addWidget(self._connection_card())
        side.addWidget(self._capture_card())
        side.addWidget(self._dataset_card())
        side.addStretch(1)
        side_widget = QWidget()
        side_widget.setLayout(side)
        body.addWidget(scroll_column(side_widget, 356))
        root.addLayout(body, 1)

    def _connection_card(self) -> Card:
        card = Card("Connection", "Source and network endpoint")
        form = QFormLayout()
        form.setSpacing(8)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self.source_combo = QComboBox()
        self.source_combo.addItem("Android IP camera (MJPEG)", self.KIND_ANDROID)
        self.source_combo.addItem("Webcam / capture card", self.KIND_WEBCAM)
        self.source_combo.addItem("Image folder replay", self.KIND_FOLDER)
        self.source_combo.currentIndexChanged.connect(self._on_kind_changed)
        form.addRow("Source", self.source_combo)

        self.source_stack = QStackedWidget()
        self.source_stack.setMinimumHeight(82)
        android_page = QWidget()
        android_layout = QVBoxLayout(android_page)
        android_layout.setContentsMargins(0, 0, 0, 0)
        android_layout.setSpacing(4)
        self.url_edit = QLineEdit(self.config.stream_url)
        self.url_edit.setObjectName("Mono")
        self.url_edit.setPlaceholderText("http://192.168.1.10:8080/stream")
        self.url_edit.editingFinished.connect(self._persist_source_settings)
        android_layout.addWidget(self.url_edit)
        hint = QLabel("Shown on the Android streamer screen. Phone and PC must share Wi-Fi.")
        hint.setObjectName("Dim")
        hint.setWordWrap(True)
        android_layout.addWidget(hint)
        self.source_stack.addWidget(android_page)

        webcam_page = QWidget()
        webcam_layout = QHBoxLayout(webcam_page)
        webcam_layout.setContentsMargins(0, 0, 0, 0)
        webcam_layout.setSpacing(8)
        webcam_label = QLabel("Device")
        webcam_label.setObjectName("Muted")
        self.webcam_spin = QSpinBox()
        self.webcam_spin.setRange(0, 8)
        self.webcam_spin.setValue(int(self.config.webcam_index))
        self.webcam_spin.valueChanged.connect(self._persist_source_settings)
        webcam_layout.addWidget(webcam_label)
        webcam_layout.addWidget(self.webcam_spin, 1)
        self.source_stack.addWidget(webcam_page)

        folder_page = QWidget()
        folder_layout = QVBoxLayout(folder_page)
        folder_layout.setContentsMargins(0, 0, 0, 0)
        folder_layout.setSpacing(4)
        folder_row = QHBoxLayout()
        folder_row.setSpacing(6)
        self.folder_edit = QLineEdit(self.config.image_folder)
        self.folder_edit.setPlaceholderText("Folder with images")
        self.folder_edit.editingFinished.connect(self._persist_source_settings)
        browse = QPushButton("…")
        browse.setObjectName("Ghost")
        browse.setFixedWidth(38)
        browse.clicked.connect(self._browse_source_folder)
        folder_row.addWidget(self.folder_edit, 1)
        folder_row.addWidget(browse)
        folder_layout.addLayout(folder_row)
        folder_hint = QLabel("Replays images at 4 fps - handy for testing inference offline.")
        folder_hint.setObjectName("Dim")
        folder_hint.setWordWrap(True)
        folder_layout.addWidget(folder_hint)
        self.source_stack.addWidget(folder_page)

        form.addRow("Details", self.source_stack)
        card.add_layout(form)

        self.connect_button = QPushButton("Connect stream")
        self.connect_button.setObjectName("Primary")
        self.connect_button.clicked.connect(self._toggle_source)
        card.add(self.connect_button)

        self.connection_status = KeyValueRow("Status", "Idle")
        card.add(self.connection_status)
        card.add(divider())
        self.error_label = QLabel("")
        self.error_label.setObjectName("Danger")
        self.error_label.setWordWrap(True)
        self.error_label.setVisible(False)
        card.add(self.error_label)
        return card

    def _capture_card(self) -> Card:
        card = Card("Dataset capture", "Frames are stored as JPEG at full stream resolution")
        self.capture_button = QPushButton("Capture frame")
        self.capture_button.setObjectName("Primary")
        self.capture_button.setMinimumHeight(36)
        self.capture_button.clicked.connect(self._capture_current)
        self.capture_button.setEnabled(False)
        card.add(self.capture_button)

        auto_row = QHBoxLayout()
        auto_row.setSpacing(8)
        self.auto_check = QCheckBox("Auto-capture")
        self.auto_check.toggled.connect(self._toggle_auto)
        self.interval_spin = QDoubleSpinBox()
        self.interval_spin.setRange(0.3, 30.0)
        self.interval_spin.setSingleStep(0.5)
        self.interval_spin.setValue(2.0)
        self.interval_spin.setSuffix(" s")
        self.interval_spin.valueChanged.connect(self._on_interval_changed)
        auto_row.addWidget(self.auto_check)
        auto_row.addStretch(1)
        auto_row.addWidget(self.interval_spin)
        card.add_layout(auto_row)

        burst_row = QHBoxLayout()
        burst_row.setSpacing(8)
        self.burst_spin = QSpinBox()
        self.burst_spin.setRange(2, 60)
        self.burst_spin.setValue(5)
        self.burst_button = QPushButton("Burst")
        self.burst_button.setObjectName("Ghost")
        self.burst_button.clicked.connect(self._start_burst)
        self.burst_button.setEnabled(False)
        burst_row.addWidget(self.burst_spin)
        burst_row.addWidget(self.burst_button, 1)
        card.add_layout(burst_row)

        self.capture_feedback = QLabel("Connect a source, then capture.")
        self.capture_feedback.setObjectName("Dim")
        self.capture_feedback.setWordWrap(True)
        card.add(self.capture_feedback)
        return card

    def _dataset_card(self) -> Card:
        card = Card("Project dataset")
        self.dataset_project = KeyValueRow("Project", "None open")
        self.dataset_images = KeyValueRow("Images", "0")
        self.dataset_labeled = KeyValueRow("Labeled", "0")
        self.dataset_classes = KeyValueRow("Classes", "-")
        card.add(self.dataset_project)
        card.add(self.dataset_images)
        card.add(self.dataset_labeled)
        card.add(self.dataset_classes)
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.import_button = QPushButton("Import images")
        self.import_button.setObjectName("Ghost")
        self.import_button.clicked.connect(self._import_images)
        self.labeling_button = QPushButton("Label data →")
        self.labeling_button.clicked.connect(self.openLabelingRequested.emit)
        buttons.addWidget(self.import_button)
        buttons.addWidget(self.labeling_button, 1)
        card.add_layout(buttons)
        return card

    # --------------------------------------------------------------- project
    def set_project(self, project: Project | None) -> None:
        if self.source is not None:
            self._stop_source()
        self.project = project
        if project:
            self.dataset_project.set(project.name)
        else:
            self.dataset_project.set("None open")
        self._refresh_stats()
        self._update_enabled()

    def _refresh_stats(self) -> None:
        if not self.project:
            self.dataset_images.set("0")
            self.dataset_labeled.set("0")
            self.dataset_classes.set("-")
            return
        stats = self.project.stats()
        self.dataset_images.set(str(stats.total_images))
        self.dataset_labeled.set(f"{stats.labeled_images} / {stats.total_images}")
        self.dataset_classes.set(str(len(self.project.classes)))

    def _update_enabled(self) -> None:
        has_project = self.project is not None
        live = self.source is not None and self.source.is_running
        self.capture_button.setEnabled(has_project and live)
        self.burst_button.setEnabled(has_project and live)
        self.import_button.setEnabled(has_project)

    # ---------------------------------------------------------------- source
    def _selected_kind(self) -> str:
        return str(self.source_combo.currentData())

    def _on_kind_changed(self, index: int) -> None:
        self.source_stack.setCurrentIndex(index)
        if self.source is not None:
            self._stop_source()
        self._persist_source_settings()

    def _persist_source_settings(self) -> None:
        self.config.stream_url = self.url_edit.text().strip()
        self.config.webcam_index = int(self.webcam_spin.value())
        self.config.image_folder = self.folder_edit.text().strip()

    def _browse_source_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose image folder", self.folder_edit.text() or str(Path.home()))
        if folder:
            self.folder_edit.setText(folder)
            self._persist_source_settings()

    def _toggle_source(self) -> None:
        if self.source is not None and self.source.is_running:
            self._stop_source()
        else:
            self._start_source()

    def _start_source(self) -> None:
        self._persist_source_settings()
        self.error_label.setVisible(False)
        kind = self._selected_kind()
        try:
            if kind == self.KIND_ANDROID:
                url = self.url_edit.text().strip()
                if not url.startswith(("http://", "https://")):
                    raise ProjectError("Enter a full MJPEG URL, e.g. http://192.168.1.10:8080/stream")
                source: FrameSource = MjpegSource(url)
                self._capture_prefix = "android"
            elif kind == self.KIND_WEBCAM:
                source = WebcamSource(self.webcam_spin.value())
                self._capture_prefix = "webcam"
            else:
                folder = self.folder_edit.text().strip()
                if not folder:
                    raise ProjectError("Choose an image folder to replay.")
                source = FolderSource(folder, fps=4.0)
                self._capture_prefix = "replay"
            source.start()
        except (RuntimeError, ProjectError, OSError) as exc:
            self._show_error(str(exc))
            return
        self.source = source
        self._last_capture_seq = -1
        self._burst_stalls = 0
        self.connect_button.setText("Disconnect")
        self.source_badge.setText("LIVE")
        self.source_badge.setObjectName("PillSuccess")
        self.source_badge.style().unpolish(self.source_badge)
        self.source_badge.style().polish(self.source_badge)
        self.stream_info.setText(f"Connecting to {kind}…")
        self.video.set_status("Connecting…", "warn")
        self._update_enabled()
        log.info("Source started: %s", kind)

    def _stop_source(self) -> None:
        if self.source is not None:
            self.source.stop()
            self.source = None
        self.connect_button.setText("Connect stream")
        self.source_badge.setText("Offline")
        self.source_badge.setObjectName("PillDanger")
        self.source_badge.style().unpolish(self.source_badge)
        self.source_badge.style().polish(self.source_badge)
        self.stream_info.setText("No source connected")
        self.resolution_label.setText("-")
        self.fps_label.setText("- fps")
        self._last_capture_seq = -1
        self._burst_stalls = 0
        self.auto_check.setChecked(False)
        self._burst_timer.stop()
        self._burst_remaining = 0
        self.video.set_status("", "muted")
        self.video.set_placeholder("Waiting for a stream", "Start the Android app, then connect.")
        self._update_enabled()

    def stop_source(self) -> None:
        self._stop_source()

    def _show_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.setVisible(True)
        self.connection_status.set("Error", theme.DANGER)
        log.warning(message)

    # ---------------------------------------------------------------- preview
    def _refresh_preview(self) -> None:
        source = self.source
        if source is None:
            return
        packet = source.latest()
        status = source.status()
        if packet is not None:
            self.video.set_frame(packet.image)
            self.resolution_label.setText(f"{status.width} × {status.height}")
            self.fps_label.setText(f"{status.fps:.0f} fps")
            self.stream_info.setText(status.message)
            if status.connected:
                self.video.set_status(status.message, "live")
                self.connection_status.set("Streaming", theme.SUCCESS)
                self.error_label.setVisible(False)
            else:
                self.video.set_status(status.message, "warn")
        else:
            self.video.set_placeholder("Connecting…", "Waiting for the first frame")
            if not status.connected:
                self.connection_status.set(status.message, theme.WARNING)
                self.video.set_status(status.message, "error")
        self._update_enabled()

    # ----------------------------------------------------------------- capture
    def _set_feedback(self, text: str, color: str | None = None) -> None:
        self.capture_feedback.setText(text)
        self.capture_feedback.setStyleSheet(f"color: {color};" if color else "")

    def _capture_problem(self) -> str | None:
        """Explain why capture cannot run right now, or return None if it can."""
        if self.project is None:
            return "Open or create a project before capturing frames."
        source = self.source
        if source is None:
            return "Connect a source before capturing frames."
        if not source.is_running:
            return "The source has stopped - reconnect it before capturing."
        return None

    def _capture_current(self) -> None:
        problem = self._capture_problem()
        if problem is not None:
            self._set_feedback(problem, theme.WARNING)
            return
        assert self.project is not None and self.source is not None
        packet = self.source.latest()
        if packet is None:
            self._set_feedback("No frame received yet - waiting for the stream.", theme.TEXT_MUTED)
            return
        if packet.sequence == self._last_capture_seq:
            self._set_feedback("Waiting for a new frame…", theme.TEXT_MUTED)
            return
        try:
            name = self.project.add_image_array(packet.image, prefix=self._capture_prefix)
        except ProjectError as exc:
            self._set_feedback(f"Could not save frame: {exc}", theme.DANGER)
            return
        except OSError as exc:
            self._set_feedback(f"Could not write the image: {exc}", theme.DANGER)
            return
        self._last_capture_seq = packet.sequence
        if self._auto_timer.isActive():
            self._set_feedback(
                f"Saved {name} · auto every {self.interval_spin.value():.1f} s",
                theme.SUCCESS,
            )
        else:
            self._set_feedback(f"Saved {name}", theme.SUCCESS)
        self._refresh_stats()
        self.imagesAdded.emit([name])

    def _on_interval_changed(self, seconds: float) -> None:
        """Apply a new interval immediately instead of only on the next toggle."""
        if self._auto_timer.isActive():
            self._auto_timer.start(max(300, int(seconds * 1000)))
            self._set_feedback(
                f"Auto-capture on · every {seconds:.1f} s", theme.ACCENT
            )

    def _toggle_auto(self, enabled: bool) -> None:
        if not enabled:
            self._auto_timer.stop()
            if self.source is not None:
                self._set_feedback("Auto-capture stopped.", theme.TEXT_MUTED)
            return
        problem = self._capture_problem()
        if problem is not None:
            # Uncheck without re-entering this handler, then explain why.
            self.auto_check.blockSignals(True)
            self.auto_check.setChecked(False)
            self.auto_check.blockSignals(False)
            self._set_feedback(problem, theme.WARNING)
            return
        self._auto_timer.start(int(self.interval_spin.value() * 1000))
        # Grab the current frame straight away; waiting a full interval feels broken.
        self._capture_current()

    def _auto_capture(self) -> None:
        problem = self._capture_problem()
        if problem is not None:
            self.auto_check.blockSignals(True)
            self.auto_check.setChecked(False)
            self.auto_check.blockSignals(False)
            self._auto_timer.stop()
            self._set_feedback(f"Auto-capture stopped. {problem}", theme.WARNING)
            return
        try:
            self._capture_current()
        except Exception:  # noqa: BLE001 - a timer callback must not die silently
            log.exception("Auto-capture failed")
            self._set_feedback("Auto-capture hit an unexpected error - see the log.", theme.DANGER)

    def _start_burst(self) -> None:
        problem = self._capture_problem()
        if problem is not None:
            self._set_feedback(problem, theme.WARNING)
            return
        self._burst_remaining = int(self.burst_spin.value())
        self._burst_stalls = 0
        self._last_capture_seq = -1
        self._burst_timer.start()
        self._set_feedback(f"Burst: capturing {self._burst_remaining} frames…", theme.ACCENT)

    def _burst_tick(self) -> None:
        if self._burst_remaining <= 0 or self.project is None or self.source is None:
            self._burst_timer.stop()
            return
        packet = self.source.latest()
        if packet is not None and packet.sequence != self._last_capture_seq:
            self._burst_stalls = 0
            self._capture_current()
            if self._last_capture_seq == packet.sequence:
                self._burst_remaining -= 1
            if self._burst_remaining <= 0:
                self._burst_timer.stop()
                self._set_feedback(
                    f"Burst complete - {self.project.stats().total_images} images in dataset.",
                    theme.SUCCESS,
                )
            return
        self._burst_stalls += 1
        if self._burst_stalls >= 40:
            self._burst_timer.stop()
            self._burst_remaining = 0
            self._set_feedback(
                "Burst stopped - no new frames arrived from the source.", theme.WARNING
            )

    def _import_images(self) -> None:
        if self.project is None:
            self._set_feedback("Open a project before importing images.", theme.WARNING)
            return
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Import images",
            self.project.root.as_posix(),
            "Images (*.jpg *.jpeg *.png *.bmp *.webp)",
        )
        if not files:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            added = self.project.import_images(files, prefix="img")
        finally:
            QApplication.restoreOverrideCursor()
        if added:
            self._set_feedback(f"Imported {len(added)} image(s).", theme.SUCCESS)
            self._refresh_stats()
            self.imagesAdded.emit(added)
        else:
            self._set_feedback("No supported images were imported.", theme.WARNING)

    def on_images_changed(self) -> None:
        self._refresh_stats()

    def apply_config(self) -> None:
        self.url_edit.setText(self.config.stream_url)
        self.webcam_spin.setValue(int(self.config.webcam_index))
        self.folder_edit.setText(self.config.image_folder)
