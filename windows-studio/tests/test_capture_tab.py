"""Capture-tab behaviour: auto-capture must be obvious and self-repairing."""

from __future__ import annotations

import io
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

from visionstudio.core.config import AppConfig
from visionstudio.core.project import Project
from visionstudio.ui.capture_tab import CaptureTab


@pytest.fixture(scope="session")
def qt_app():
    app = QApplication.instance() or QApplication([])
    yield app


def pump(app: QApplication, seconds: float) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


def make_frames(folder, count: int = 10) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        buffer = io.BytesIO()
        Image.new("RGB", (160, 120), (index * 20 % 255, 40, 90)).save(buffer, format="JPEG")
        (folder / f"{index:03d}.jpg").write_bytes(buffer.getvalue())


def make_tab(qt_app, tmp_path, connected: bool) -> tuple[CaptureTab, Project]:
    project = Project.create(tmp_path / "project", "Test", ["object"])
    frames = tmp_path / "frames"
    make_frames(frames)

    tab = CaptureTab(AppConfig())
    tab.source_combo.setCurrentIndex(2)  # image folder replay
    tab.folder_edit.setText(str(frames))
    tab._persist_source_settings()
    if connected:
        tab.set_project(project)
        tab._start_source()
        end = time.monotonic() + 5.0
        while time.monotonic() < end and tab.source.latest() is None:
            qt_app.processEvents()
            time.sleep(0.02)
        assert tab.source is not None and tab.source.latest() is not None
    return tab, project


def test_auto_capture_requires_a_project(qt_app, tmp_path):
    tab, _ = make_tab(qt_app, tmp_path, connected=False)
    try:
        tab.auto_check.setChecked(True)
        assert not tab.auto_check.isChecked()
        assert not tab._auto_timer.isActive()
        assert "project" in tab.capture_feedback.text().lower()
    finally:
        tab.deleteLater()


def test_auto_capture_saves_immediately_and_follows_interval(qt_app, tmp_path):
    tab, project = make_tab(qt_app, tmp_path, connected=True)
    try:
        tab.interval_spin.setValue(2.0)
        tab.auto_check.setChecked(True)
        # Enabling must grab the current frame without waiting a full interval.
        assert project.stats().total_images == 1

        tab.interval_spin.setValue(0.3)
        assert tab._auto_timer.interval() == 300
        before = project.stats().total_images
        pump(qt_app, 1.5)
        assert project.stats().total_images >= before + 3
    finally:
        tab.stop_source()
        tab.deleteLater()


def test_auto_capture_stops_when_the_source_dies(qt_app, tmp_path):
    tab, _ = make_tab(qt_app, tmp_path, connected=True)
    try:
        tab.auto_check.setChecked(True)
        assert tab.auto_check.isChecked()

        tab.source.stop()
        tab._auto_timer.timeout.emit()
        qt_app.processEvents()

        assert not tab.auto_check.isChecked()
        assert not tab._auto_timer.isActive()
        assert "stopped" in tab.capture_feedback.text().lower()
    finally:
        tab.stop_source()
        tab.deleteLater()
