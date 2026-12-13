"""Offscreen UI smoke test used during development.

Run:  py tools/smoke_ui.py
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402
from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from visionstudio.core.config import AppConfig  # noqa: E402
from visionstudio.core.geometry import Box  # noqa: E402
from visionstudio.core.project import Project  # noqa: E402
from visionstudio.inference.demo import write_demo_model  # noqa: E402
from visionstudio.streaming.sources import FolderSource  # noqa: E402
from visionstudio.ui.inference_worker import InferenceWorker  # noqa: E402
from visionstudio.ui.main_window import MainWindow  # noqa: E402
from visionstudio.ui.theme import apply_theme  # noqa: E402


def jpeg(color) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (640, 360), color).save(buffer, format="JPEG")
    return buffer.getvalue()


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="vs_smoke_"))
    app = QApplication([])
    apply_theme(app)

    config_path = tmp / "config.json"
    config = AppConfig(last_project="", model_path=str(tmp / "model.onnx"))
    config.save(config_path)

    project = Project.create(tmp / "project", "Smoke Project", ["object", "face"])
    for index, color in enumerate([(60, 90, 140), (140, 90, 60), (60, 140, 90)]):
        name = project.add_image_bytes(jpeg(color), prefix="frame")
        project.save_boxes(name, [Box(index % 2, 100, 60, 400, 300)])
    images = project.images
    write_demo_model(tmp / "model.onnx")

    window = MainWindow(config_path)
    window._set_project(project)
    window.resize(1440, 900)
    window.show()
    app.processEvents()

    for index in range(4):
        window.tabs.setCurrentIndex(index)
        app.processEvents()
        window.grab().save(str(tmp / f"tab_{index}.png"))

    labeling = window.labeling_tab
    labeling.image_list.setCurrentRow(1)
    app.processEvents()
    assert labeling.canvas.has_image(), "labeling canvas did not load an image"
    labeling.canvas.select_box(0)
    labeling.save_now()

    # Live inference with the folder source and the demo model.
    inference = window.inference_tab
    window.tabs.setCurrentIndex(3)
    inference.model_edit.setText(str(tmp / "model.onnx"))
    assert inference._load_model(), "demo model failed to load"
    folder = tmp / "frames"
    folder.mkdir()
    for color in [(30, 60, 90), (90, 60, 30)]:
        (folder / f"{len(list(folder.iterdir()))}.jpg").write_bytes(jpeg(color))
    inference.folder_edit.setText(str(folder))
    inference.source_combo.setCurrentIndex(2)
    inference.fps_spin.setValue(10)

    results = {"count": 0}

    def on_result(packet, detections):
        results["count"] += 1

    inference.start_inference()
    assert inference.worker is not None
    inference.worker.resultReady.connect(on_result)

    QTimer.singleShot(2500, app.quit)
    app.exec()
    inference.stop_inference()
    app.processEvents()
    window.grab().save(str(tmp / "tab_inference.png"))
    window.close()
    app.processEvents()

    assert results["count"] > 0, "inference worker produced no results"
    print(f"smoke ok: 4 tabs rendered, {len(images)} labeled images, "
          f"{results['count']} inference frames, artifacts in {tmp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
