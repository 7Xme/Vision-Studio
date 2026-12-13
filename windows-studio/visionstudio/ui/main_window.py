"""Main window: project lifecycle, navigation and cross-tab wiring."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..core.config import AppConfig
from ..core.project import Project, ProjectError
from . import theme
from .capture_tab import CaptureTab
from .inference_tab import InferenceTab
from .labeling_tab import LabelingTab
from .training_tab import TrainingTab

log = logging.getLogger(__name__)


class NewProjectDialog(QDialog):
    def __init__(self, parent: QWidget | None = None, start_dir: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle("New Vision Studio project")
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(12)

        title = QLabel("Create a dataset project")
        title.setObjectName("H1")
        subtitle = QLabel("Images, YOLO labels, training runs and exported models live in one folder.")
        subtitle.setObjectName("Muted")
        subtitle.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(subtitle)

        layout.addWidget(self._label("Project name"))
        self.name_edit = QLineEdit("My Detection Project")
        layout.addWidget(self.name_edit)

        layout.addWidget(self._label("Folder"))
        folder_row = QHBoxLayout()
        folder_row.setSpacing(6)
        self.folder_edit = QLineEdit(start_dir)
        browse = QPushButton("Browse…")
        browse.setObjectName("Ghost")
        browse.clicked.connect(self._browse)
        folder_row.addWidget(self.folder_edit, 1)
        folder_row.addWidget(browse)
        layout.addLayout(folder_row)

        hint = QLabel("The folder must be empty or new.")
        hint.setObjectName("Dim")
        layout.addWidget(hint)

        layout.addWidget(self._label("Classes (comma separated)"))
        self.classes_edit = QLineEdit("object, face")
        layout.addWidget(self.classes_edit)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Ok
        )
        ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok.setText("Create project")
        ok.setObjectName("Primary")
        buttons.accepted.connect(self._validate)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def _label(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("Muted")
        return label

    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose project folder", self.folder_edit.text())
        if folder:
            self.folder_edit.setText(folder)
            if self.folder_edit.text() and not self.name_edit.text().strip():
                self.name_edit.setText(Path(folder).name)

    def _validate(self) -> None:
        if not self.name_edit.text().strip():
            QMessageBox.warning(self, "Missing name", "Give the project a name.")
            return
        if not self.folder_edit.text().strip():
            QMessageBox.warning(self, "Missing folder", "Choose a folder for the project.")
            return
        self.accept()

    @property
    def project_name(self) -> str:
        return self.name_edit.text().strip()

    @property
    def folder(self) -> Path:
        return Path(self.folder_edit.text().strip())

    @property
    def classes(self) -> list[str]:
        raw = self.classes_edit.text().replace(";", ",")
        return [part.strip() for part in raw.split(",") if part.strip()] or ["object"]


class MainWindow(QMainWindow):
    def __init__(self, config_path: Path | None = None) -> None:
        super().__init__()
        self.config = AppConfig.load(config_path)
        self._config_path = config_path
        self.project: Project | None = None
        self.setWindowTitle("Vision Studio")
        self.resize(1440, 900)
        self.setMinimumSize(1180, 720)
        self._build_ui()
        self._wire_signals()
        self._install_shortcuts()
        self._refresh_project_ui()
        self.show_status("Ready.")

    # ------------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("Root")
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = QFrame()
        header.setObjectName("HeaderBar")
        header.setFixedHeight(70)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(22, 12, 22, 12)
        header_layout.setSpacing(14)

        brand_column = QVBoxLayout()
        brand_column.setSpacing(1)
        brand_row = QHBoxLayout()
        brand_row.setSpacing(8)
        brand = QLabel("VISION STUDIO")
        brand.setObjectName("Brand")
        accent = QLabel("●")
        accent.setStyleSheet(f"color: {theme.ACCENT}; font-size: 10px;")
        brand_row.addWidget(brand)
        brand_row.addWidget(accent)
        brand_row.addStretch(1)
        tagline = QLabel("Capture  ·  Label  ·  Train  ·  Narrate")
        tagline.setObjectName("Dim")
        brand_column.addLayout(brand_row)
        brand_column.addWidget(tagline)
        header_layout.addLayout(brand_column)

        header_layout.addStretch(1)

        project_column = QVBoxLayout()
        project_column.setSpacing(2)
        self.project_name_label = QLabel("No project open")
        self.project_name_label.setObjectName("H2")
        self.project_name_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.project_meta_label = QLabel("Create or open a project to begin")
        self.project_meta_label.setObjectName("Dim")
        self.project_meta_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        project_column.addWidget(self.project_name_label)
        project_column.addWidget(self.project_meta_label)
        header_layout.addLayout(project_column)

        self.new_button = QPushButton("New project")
        self.new_button.setObjectName("Ghost")
        self.new_button.clicked.connect(self.new_project)
        self.open_button = QPushButton("Open project")
        self.open_button.setObjectName("Primary")
        self.open_button.clicked.connect(self.open_project)
        header_layout.addSpacing(8)
        header_layout.addWidget(self.new_button)
        header_layout.addWidget(self.open_button)
        root.addWidget(header)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setDrawBase(False)
        self.capture_tab = CaptureTab(self.config)
        self.labeling_tab = LabelingTab()
        self.training_tab = TrainingTab(self.config)
        self.inference_tab = InferenceTab(self.config)
        self.tabs.addTab(self.capture_tab, "Capture & Stream")
        self.tabs.addTab(self.labeling_tab, "Labeling")
        self.tabs.addTab(self.training_tab, "Training & Export")
        self.tabs.addTab(self.inference_tab, "Live Inference")
        root.addWidget(self.tabs, 1)
        self.setCentralWidget(central)

        status = self.statusBar()
        self.status_left = QLabel("Ready")
        self.status_project = QLabel("No project")
        self.status_project.setObjectName("Muted")
        status.addWidget(self.status_left, 1)
        status.addPermanentWidget(self.status_project)

    def _wire_signals(self) -> None:
        self.capture_tab.openLabelingRequested.connect(lambda: self.tabs.setCurrentIndex(1))
        self.capture_tab.imagesAdded.connect(self._on_images_added)
        self.capture_tab.openInferenceRequested.connect(lambda: self.tabs.setCurrentIndex(3))
        self.labeling_tab.labelingChanged.connect(self._on_labeling_changed)
        self.labeling_tab.imagesChanged.connect(self._on_images_changed)
        self.training_tab.modelReady.connect(self._on_model_ready)
        self.training_tab.datasetPrepared.connect(
            lambda summary: self.show_status(
                f"Dataset ready: {summary.train_images} train / {summary.val_images} val images."
            )
        )

    def _install_shortcuts(self) -> None:
        for keys, slot in (("Ctrl+N", self.new_project), ("Ctrl+O", self.open_project)):
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(slot)

    # --------------------------------------------------------------- project
    def new_project(self) -> None:
        if not self._stop_training_if_running():
            return
        default = Path(self.config.last_project).parent if self.config.last_project else Path.home()
        dialog = NewProjectDialog(self, str(default))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._shutdown_runtime()
        try:
            project = Project.create(dialog.folder, dialog.project_name, dialog.classes)
        except (ProjectError, OSError) as exc:
            QMessageBox.critical(self, "Cannot create project", str(exc))
            return
        self._set_project(project)
        self.show_status(f"Created project '{project.name}'.")

    def open_project(self) -> None:
        if not self._stop_training_if_running():
            return
        start = self.config.last_project or str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Open Vision Studio project", start)
        if not folder:
            return
        self._shutdown_runtime()
        try:
            project = Project.open(folder)
        except (ProjectError, OSError) as exc:
            QMessageBox.critical(self, "Cannot open project", str(exc))
            return
        self._set_project(project)
        self.show_status(f"Opened project '{project.name}'.")

    def _set_project(self, project: Project) -> None:
        self.project = project
        self.config.last_project = str(project.root)
        self.capture_tab.set_project(project)
        self.labeling_tab.set_project(project)
        self.training_tab.set_project(project)
        self.inference_tab.set_project(project)
        self._refresh_project_ui()
        self.tabs.setCurrentIndex(0)

    def _shutdown_runtime(self) -> None:
        if self.project is not None:
            self.labeling_tab.flush()
        self.capture_tab.stop_source()
        self.inference_tab.stop_inference()

    def _stop_training_if_running(self) -> bool:
        if not self.training_tab.is_busy:
            return True
        answer = QMessageBox.question(
            self,
            "Training in progress",
            "A training or export job is still running.\n\n"
            "Stop it and switch projects? The run will be cancelled.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return False
        self.training_tab.cancel_job()
        return True

    def _refresh_project_ui(self) -> None:
        if self.project is None:
            self.project_name_label.setText("No project open")
            self.project_meta_label.setText("Create or open a project to begin")
            self.project_meta_label.setToolTip("")
            self.status_project.setText("No project")
            self.setWindowTitle("Vision Studio")
            return
        stats = self.project.stats()
        self.project_name_label.setText(self.project.name)
        self.project_meta_label.setText(
            f"{stats.total_images} images  ·  {stats.labeled_images} labeled  ·  {len(self.project.classes)} classes"
        )
        self.project_meta_label.setToolTip(str(self.project.root))
        self.status_project.setText(str(self.project.root))
        self.setWindowTitle(f"{self.project.name} — Vision Studio")

    def _on_images_added(self, names: list) -> None:
        self.labeling_tab.on_images_added()
        self.training_tab.refresh()
        self._refresh_project_ui()
        if names:
            self.show_status(f"Captured {len(names)} frame(s).")

    def _on_labeling_changed(self) -> None:
        self.training_tab.refresh()
        self._refresh_project_ui()

    def _on_images_changed(self) -> None:
        self.capture_tab.on_images_changed()
        self.training_tab.refresh()
        self._refresh_project_ui()
        if self.project is not None:
            self.labeling_tab.on_images_added()

    def _on_model_ready(self, path: str) -> None:
        self.inference_tab.set_model(path)
        self.tabs.setCurrentIndex(3)
        self.show_status(f"Model loaded: {Path(path).name}")

    # -------------------------------------------------------------- lifecycle
    def show_status(self, message: str, timeout_ms: int = 6000) -> None:
        self.status_left.setText(message)
        if timeout_ms:
            from PySide6.QtCore import QTimer

            QTimer.singleShot(timeout_ms, lambda: self.status_left.setText("Ready"))

    def restore_last_project(self) -> None:
        path = self.config.last_project
        if not path or not Path(path).exists():
            return
        try:
            project = Project.open(path)
        except (ProjectError, OSError) as exc:
            log.warning("Could not reopen last project: %s", exc)
            self.show_status(f"Last project could not be opened: {exc}")
            return
        self._set_project(project)
        self.show_status(f"Reopened '{project.name}'.")

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self.project is not None:
            self.labeling_tab.flush()
        self.capture_tab.stop_source()
        self.inference_tab.shutdown()
        if self.project is not None:
            self.config.last_project = str(self.project.root)
        if self.training_tab.is_busy:
            self.training_tab.cancel_job()
        self.training_tab.flush()
        self.config.save(self._config_path)
        super().closeEvent(event)
