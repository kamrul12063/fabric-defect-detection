"""Train a YOLO detector for knitted-fabric defects.

    python train.py --model yolov8s.pt --epochs 150 --imgsz 640

Fabric images have small, thin defects (needle lines, single loops), so:
  * higher resolution (640-960) helps more than a bigger model
  * no vertical flip / strong rotation: wale direction carries meaning
  * mosaic is kept, colour jitter reduced (dyed vs. grey fabric)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--data", default=str(ROOT / "configs/fabric_defects.yaml"))
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="0 for GPU, cpu for CPU")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(ROOT / "runs"),
        name="fabric",
        patience=30,
        flipud=0.0,
        fliplr=0.5,
        degrees=3.0,
        hsv_h=0.005,
        hsv_s=0.3,
        hsv_v=0.3,
        mosaic=1.0,
        seed=0,
    )
    metrics = model.val(split="test")
    print(f"test mAP50={metrics.box.map50:.3f}  mAP50-95={metrics.box.map:.3f}")


if __name__ == "__main__":
    main()
