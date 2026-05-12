"""Evaluate a trained CA-YOLOv8n checkpoint on the held-out test split.

Usage
-----
    python scripts/eval.py \
        --weights weights/ca_yolov8n_best.pt \
        --data    path/to/data.yaml \
        --split   test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import __main__
from ca_yolov8n import CoordAtt, h_swish
__main__.CoordAtt = CoordAtt
__main__.h_swish = h_swish

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate CA-YOLOv8n on the tea-disease dataset.")
    p.add_argument("--weights", required=True, help="Path to the .pt checkpoint.")
    p.add_argument("--data",    required=True, help="Path to the dataset YAML.")
    p.add_argument("--split",   default="test", choices=["train", "val", "test"])
    p.add_argument("--imgsz",   type=int, default=640)
    p.add_argument("--batch",   type=int, default=16)
    p.add_argument("--device",  default="0")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)
    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        plots=True,
    )

    box = metrics.box
    print()
    print(f"=== Aggregate metrics on the '{args.split}' split ===")
    print(f"  Precision (mean) : {box.mp:.4f}")
    print(f"  Recall    (mean) : {box.mr:.4f}")
    print(f"  mAP@50           : {box.map50:.4f}")
    print(f"  mAP@50-95        : {box.map:.4f}")
    print(f"  Inference speed  : {metrics.speed['inference']:.2f} ms / image")


if __name__ == "__main__":
    main()
