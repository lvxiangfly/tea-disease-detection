"""Train CA-YOLOv8n on the tea-disease dataset.

Usage
-----
    python scripts/train.py --data path/to/data.yaml \
        --epochs 150 --batch 16 --imgsz 640

The dataset (9,591 images, 8 classes) is hosted on figshare:
    https://doi.org/10.6084/m9.figshare.32253357
Download the bundle, unzip it, and point ``--data`` to its ``data.yaml``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Register the custom CoordAtt symbols so Ultralytics' YAML parser can resolve them.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import __main__
from ca_yolov8n import CoordAtt, h_swish
__main__.CoordAtt = CoordAtt
__main__.h_swish = h_swish

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CA-YOLOv8n.")
    p.add_argument("--data", required=True,
                   help="Path to the dataset YAML (e.g. tea_disease_dataset/data.yaml).")
    p.add_argument("--model-cfg", default="ca_yolov8n/CA_yolov8n.yaml",
                   help="Model architecture YAML.")
    p.add_argument("--weights", default="",
                   help="Optional initial weights (e.g. yolov8n.pt). Empty = train from scratch.")
    p.add_argument("--epochs",  type=int, default=150)
    p.add_argument("--batch",   type=int, default=16)
    p.add_argument("--imgsz",   type=int, default=640)
    p.add_argument("--patience", type=int, default=30,
                   help="Early-stopping patience (epochs without improvement).")
    p.add_argument("--device",  default="0",
                   help="'cpu', '0', '0,1', etc.")
    p.add_argument("--project", default="runs/train",
                   help="Parent directory for run outputs.")
    p.add_argument("--name",    default="ca_yolov8n",
                   help="Sub-folder name for this run.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.model_cfg)
    if args.weights:
        model = YOLO(args.weights)

    model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        patience=args.patience,
        device=args.device,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
