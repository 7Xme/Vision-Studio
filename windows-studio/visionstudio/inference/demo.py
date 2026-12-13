"""Synthetic ONNX detector used for smoke tests and UI demos.

It is a real ONNX graph with a YOLO-style raw output, so the full pipeline
(letterbox -> ONNX Runtime -> decode -> NMS -> narration) can be exercised
without downloading model weights.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def write_demo_model(
    path: str | Path,
    imgsz: int = 640,
    class_names: tuple[str, ...] = ("demo", "object", "face"),
) -> Path:
    """Create a tiny detector that reports fixed boxes.

    The boxes are in letterbox coordinates and deliberately include two
    overlapping classes so class-aware NMS can be observed.
    """
    try:
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except ImportError as exc:  # pragma: no cover - optional test dependency
        raise RuntimeError("The 'onnx' package is required to build the demo model.") from exc

    count = len(class_names)
    anchors = 8
    prediction = np.zeros((1, 4 + count, anchors), dtype=np.float32)
    boxes = [
        (0.50, 0.50, 0.30, 0.30, 0.93),  # class 0, central
        (0.51, 0.50, 0.32, 0.31, 0.55),  # class 1, overlaps but different class
        (0.20, 0.28, 0.14, 0.22, 0.88),
        (0.80, 0.35, 0.16, 0.24, 0.71),
        (0.35, 0.78, 0.20, 0.18, 0.66),
        (0.72, 0.75, 0.22, 0.20, 0.61),
        (0.50, 0.90, 0.40, 0.10, 0.40),
        (0.10, 0.60, 0.12, 0.20, 0.35),
    ]
    for index, (cx, cy, w, h, conf) in enumerate(boxes[:anchors]):
        prediction[0, 0, index] = cx * imgsz
        prediction[0, 1, index] = cy * imgsz
        prediction[0, 2, index] = w * imgsz
        prediction[0, 3, index] = h * imgsz
        prediction[0, 4 + (index % count), index] = conf

    input_info = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, imgsz, imgsz])
    output_info = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 4 + count, anchors])
    prediction_init = numpy_helper.from_array(prediction, name="prediction")
    zero_init = numpy_helper.from_array(np.zeros((1,), dtype=np.float32), name="zero")
    shape_init = numpy_helper.from_array(np.array([1, 1, 1], dtype=np.int64), name="shape111")

    nodes = [
        helper.make_node("ReduceMean", ["images"], ["mean_all"], keepdims=1),
        helper.make_node("ReduceMean", ["mean_all"], ["mean_scalar"], axes=[1], keepdims=1),
        helper.make_node("Reshape", ["mean_scalar", "shape111"], ["mean_flat"]),
        helper.make_node("Mul", ["mean_flat", "zero"], ["zero_like"]),
        helper.make_node("Add", ["prediction", "zero_like"], ["output0"]),
    ]
    graph = helper.make_graph(
        nodes,
        "visionstudio_demo_detector",
        [input_info],
        [output_info],
        initializer=[prediction_init, zero_init, shape_init],
    )
    model = helper.make_model(
        graph,
        producer_name="Vision Studio",
        opset_imports=[helper.make_opsetid("", 13)],
    )
    model.ir_version = 8
    for key, value in {"names": str({i: n for i, n in enumerate(class_names)}), "imgsz": str(imgsz)}.items():
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = value
    onnx.checker.check_model(model)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path
