import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import prepare_dataset as pd


def test_group_key_strips_frame_number():
    assert pd.group_key("VID_20230617_frame_0123") == "VID_20230617"
    assert pd.group_key("VID_20230617_frame_0124") == "VID_20230617"
    assert pd.group_key("machine12-0007") == "machine12"


def test_group_key_keeps_plain_names():
    assert pd.group_key("hole in fleece") == "hole in fleece"


def test_frames_of_one_video_stay_in_one_split(tmp_path, monkeypatch):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    for v in range(10):
        for f in range(5):
            stem = f"VID_{v:02d}_frame_{f:04d}"
            (src / f"{stem}.jpg").write_bytes(b"img")
            (src / f"{stem}.txt").write_text(f"{v % 3} 0.5 0.5 0.1 0.1\n")
    (src / "no_label.jpg").write_bytes(b"img")

    monkeypatch.setattr(sys, "argv", ["prepare_dataset.py", "--src", str(src), "--dst", str(dst)])
    pd.main()

    seen = {}
    total = 0
    for split in ("train", "val", "test"):
        for img in (dst / "images" / split).glob("*.jpg"):
            total += 1
            assert (dst / "labels" / split / f"{img.stem}.txt").exists()
            video = pd.group_key(img.stem)
            assert seen.setdefault(video, split) == split, f"{video} is in two splits"
    assert total == 50
    assert not list(dst.rglob("no_label.*"))
