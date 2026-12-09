"""Split labelled images into train/val/test and print class statistics.

    python prepare_dataset.py --src raw_labelled --dst data/fabric_defects

--src must contain image files and YOLO .txt label files with the same stem
(the format LabelImg, CVAT or Roboflow export). Frames from the same video
are grouped by filename prefix before splitting, so near-duplicate frames
cannot end up in both train and test (that would inflate mAP).
"""
from __future__ import annotations

import argparse
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def group_key(stem: str) -> str:
    # "VID_20230617_frame_0123" -> "VID_20230617"; "hole in fleece" -> itself
    return re.sub(r"[_-]?(frame)?[_-]?\d+$", "", stem) or stem


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--split", type=float, nargs=3, default=(0.7, 0.2, 0.1))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    groups: dict[str, list[Path]] = defaultdict(list)
    for img in sorted(p for p in args.src.iterdir() if p.suffix.lower() in IMG_EXT):
        if img.with_suffix(".txt").exists():
            groups[group_key(img.stem)].append(img)
        else:
            print(f"skip (no label): {img.name}")

    keys = list(groups)
    random.Random(args.seed).shuffle(keys)
    n = len(keys)
    cut1, cut2 = int(n * args.split[0]), int(n * (args.split[0] + args.split[1]))
    parts = {"train": keys[:cut1], "val": keys[cut1:cut2], "test": keys[cut2:]}

    for split, split_keys in parts.items():
        counts: Counter = Counter()
        for sub in ("images", "labels"):
            (args.dst / sub / split).mkdir(parents=True, exist_ok=True)
        for key in split_keys:
            for img in groups[key]:
                label = img.with_suffix(".txt")
                shutil.copy2(img, args.dst / "images" / split / img.name)
                shutil.copy2(label, args.dst / "labels" / split / label.name)
                counts.update(line.split()[0] for line in label.read_text().splitlines() if line.strip())
        n_img = sum(len(groups[k]) for k in split_keys)
        print(f"{split:5s}: {n_img:4d} images, boxes per class {dict(sorted(counts.items()))}")


if __name__ == "__main__":
    main()
