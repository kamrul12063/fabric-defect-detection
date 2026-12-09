"""Run the defect detector on a machine camera / video and raise stop alerts.

    python detect_video.py --weights runs/fabric/weights/best.pt --source video.mp4
    python detect_video.py --weights best.pt --source 0          # USB camera

A single detection can be noise (lint, light reflection). An alert is raised
only when the same defect class is seen in >= N of the last M frames. On a
running circular knitting machine a real defect repeats every revolution.
Every alert is written to a CSV log (time, class, confidence, frame) and the
frame is saved as evidence.
"""
from __future__ import annotations

import argparse
import csv
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", default="0")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--window", type=int, default=15, help="frames M")
    ap.add_argument("--min-hits", type=int, default=5, help="detections N in window")
    ap.add_argument("--out", type=Path, default=Path("alerts"))
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    model = YOLO(args.weights)
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source {args.source}")

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "alerts.csv"
    new_log = not log_path.exists()
    history: dict[str, deque] = {name: deque(maxlen=args.window) for name in model.names.values()}
    active: set[str] = set()
    frame_no = 0

    with log_path.open("a", newline="") as f:
        log = csv.writer(f)
        if new_log:
            log.writerow(["timestamp", "frame", "defect", "confidence", "image"])
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_no += 1
            result = model.predict(frame, conf=args.conf, verbose=False)[0]
            seen = {}
            for box in result.boxes:
                name = model.names[int(box.cls)]
                seen[name] = max(seen.get(name, 0.0), float(box.conf))
            for name, hist in history.items():
                hist.append(name in seen)
                hits = sum(hist)
                if hits >= args.min_hits and name not in active:
                    active.add(name)
                    img = args.out / f"{datetime.now():%Y%m%d_%H%M%S}_{name}.jpg"
                    cv2.imwrite(str(img), result.plot())
                    log.writerow([datetime.now().isoformat(timespec="seconds"), frame_no, name, f"{seen.get(name, 0):.2f}", img.name])
                    f.flush()
                    print(f"[ALERT] {name} (frame {frame_no}) -> stop machine signal")
                elif hits == 0:
                    active.discard(name)
            if args.show:
                cv2.imshow("fabric defects", result.plot())
                if cv2.waitKey(1) & 0xFF == 27:
                    break
    cap.release()
    cv2.destroyAllWindows()
    print(f"Processed {frame_no} frames. Log: {log_path}")


if __name__ == "__main__":
    main()
