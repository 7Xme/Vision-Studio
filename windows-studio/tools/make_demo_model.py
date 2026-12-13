"""Generate a synthetic ONNX detector for smoke-testing Vision Studio.

Usage:
    py tools/make_demo_model.py --out demo/demo_detector.onnx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from visionstudio.inference.demo import write_demo_model  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="demo/demo_detector.onnx", help="Output .onnx path")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    path = write_demo_model(args.out, imgsz=args.imgsz)
    print(f"Wrote demo model: {path.resolve()}")
    print("Load it in the Live Inference tab, or use it from tests.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
