"""Run the 2023 YOLO-NAS prototype checkpoint (single class: 'loop').

This replaces the original draft script, which could not load the model.
The checkpoint (~890 MB, includes optimizer state) is not in the repository.

    pip install super-gradients
    python legacy/yolo_nas_infer.py --ckpt ckpt_best.pth --source video.mp4 --arch yolo_nas_l
"""
from __future__ import annotations

import argparse

from super_gradients.training import models


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--arch", default="yolo_nas_l", choices=["yolo_nas_s", "yolo_nas_m", "yolo_nas_l"])
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--out", default="output_video.mp4")
    args = ap.parse_args()

    model = models.get(args.arch, num_classes=1, checkpoint_path=args.ckpt)
    model.predict(args.source, conf=args.conf).save(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
