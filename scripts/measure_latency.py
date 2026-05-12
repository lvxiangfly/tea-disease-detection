"""Measure mean per-image inference latency of a YOLO checkpoint on a chosen device.

This is the script used to report the CPU latency figures in Table 1 of the
paper. By default it forces CPU execution to match the deployment scenario
described in the manuscript (Intel i5-13500H).

Usage
-----
    python scripts/measure_latency.py \
        --weights weights/ca_yolov8n_best.pt \
        --data    path/to/data.yaml \
        --runs    5 \
        --device  cpu
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import __main__
from ca_yolov8n import CoordAtt, h_swish
__main__.CoordAtt = CoordAtt
__main__.h_swish = h_swish

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Measure mean per-image inference latency.")
    p.add_argument("--weights", required=True)
    p.add_argument("--data",    required=True,
                   help="Dataset YAML — its 'test' split is used as the measurement set.")
    p.add_argument("--runs",    type=int, default=5,
                   help="Number of full passes over the test set.")
    p.add_argument("--imgsz",   type=int, default=640)
    p.add_argument("--batch",   type=int, default=1,
                   help="Batch size during measurement (use 1 for deployment-style timing).")
    p.add_argument("--device",  default="cpu", choices=["cpu", "0", "1", "2", "3"])
    p.add_argument("--split",   default="test", choices=["train", "val", "test"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)

    times = []
    for i in range(args.runs):
        metrics = model.val(
            data=args.data,
            split=args.split,
            device=args.device,
            imgsz=args.imgsz,
            batch=args.batch,
            plots=False,
            verbose=False,
        )
        t = metrics.speed["inference"]
        times.append(t)
        print(f"  run {i+1}/{args.runs}: {t:.2f} ms / image")

    mean = statistics.mean(times)
    stdev = statistics.stdev(times) if len(times) > 1 else 0.0
    print()
    print(f"=== {Path(args.weights).name} on {args.device.upper()} (batch={args.batch}) ===")
    print(f"  Latency : {mean:.2f} ± {stdev:.2f} ms / image  (n = {args.runs})")
    print(f"  FPS     : {1000.0 / mean:.1f}")


if __name__ == "__main__":
    main()
