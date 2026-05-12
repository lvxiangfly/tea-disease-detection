"""Run CA-YOLOv8n inference on a single image, a folder, or a video file.

Usage
-----
    # single image
    python scripts/infer.py --weights weights/ca_yolov8n_best.pt --source img.jpg

    # folder of images
    python scripts/infer.py --weights weights/ca_yolov8n_best.pt --source path/to/folder

    # video
    python scripts/infer.py --weights weights/ca_yolov8n_best.pt --source video.mp4

Annotated outputs are written to ``runs/predict/ca_yolov8n_infer``.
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
    p = argparse.ArgumentParser(description="CA-YOLOv8n inference.")
    p.add_argument("--weights", required=True)
    p.add_argument("--source",  required=True,
                   help="Image file, folder, video file, or webcam index.")
    p.add_argument("--conf",    type=float, default=0.25,
                   help="Confidence threshold for keeping a detection.")
    p.add_argument("--iou",     type=float, default=0.45,
                   help="IoU threshold for NMS.")
    p.add_argument("--imgsz",   type=int, default=640)
    p.add_argument("--device",  default="0",
                   help="'cpu' or GPU index.")
    p.add_argument("--save",    action="store_true", default=True,
                   help="Save annotated outputs.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)
    model.predict(
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        save=args.save,
        project="runs/predict",
        name="ca_yolov8n_infer",
    )


if __name__ == "__main__":
    main()
