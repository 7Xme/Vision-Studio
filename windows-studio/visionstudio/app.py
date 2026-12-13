"""Application bootstrap, logging and crash handling."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from .core.config import config_dir
from .ui.main_window import MainWindow
from .ui.theme import apply_theme

log = logging.getLogger(__name__)


def setup_logging(level: int = logging.INFO) -> Path:
    log_dir = config_dir() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "visionstudio.log"
    handlers: list[logging.Handler] = [
        RotatingFileHandler(log_file, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    ]
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    return log_file


def _install_excepthook(app: QApplication) -> None:
    def hook(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        log.critical("Unhandled exception", exc_info=(exc_type, exc_value, exc_tb))
        try:
            QMessageBox.critical(
                None,
                "Vision Studio error",
                f"An unexpected error occurred:\n\n{exc_value}\n\n"
                f"Details were written to the log file.",
            )
        except Exception:  # noqa: BLE001 - never fail inside the handler
            pass

    sys.excepthook = hook


def _configure_windows_app_id() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("VisionStudio.Studio.1")
    except Exception:  # noqa: BLE001 - cosmetic only
        pass


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    log.info("Starting Vision Studio")
    _configure_windows_app_id()
    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("Vision Studio")
    app.setApplicationDisplayName("Vision Studio")
    app.setOrganizationName("Vision Studio")
    apply_theme(app)
    _install_excepthook(app)

    window = MainWindow()
    window.show()
    QTimer.singleShot(0, window.restore_last_project)
    return app.exec()
