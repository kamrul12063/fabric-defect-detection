# Fabric Defect Detection on Circular Knitting Machines (YOLO)

[![tests](https://github.com/kamrul12063/fabric-defect-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/kamrul12063/fabric-defect-detection/actions/workflows/tests.yml)

Computer-vision system that detects knitting defects (holes, loops, needle
lines, lycra faults, …) **while the machine is running**. It raises a
stop alert before metres of faulty fabric are produced.

## Why

On a circular knitting machine a broken needle or a lycra fault repeats on
every revolution. Today it is found by the operator or by the inspection
table **after** the roll is finished. By then a whole roll (≈ 20–25 kg) can
be second quality. Commercial camera systems exist, but they are expensive for
small and medium mills.

## Approach

```
camera on take-down area ──► YOLO detector ──► temporal filter ──► alert + CSV log + evidence image
 (USB / machine-vision cam)   (8 defect classes)  (N hits in M frames)   (→ stop-motion relay, planned)
```

- **Detector:** Ultralytics YOLOv8 (`train.py`). Augmentations are chosen for
  fabric: no vertical flip, small rotation, low hue jitter.
- **Temporal filter** (`detect_video.py`): a defect must be seen in N of the
  last M frames, which removes one-frame false alarms from lint or reflections.
- **Leak-free split** (`prepare_dataset.py`): frames from the same video stay
  in the same split, so mAP is not inflated by near-duplicate frames.
- **Edge target:** NVIDIA Jetson Nano + USB machine-vision camera (hardware
  evaluated in 2023).

## Project history (honest status)

| When | What |
|---|---|
| 2023 | Prototype: labelled machine-video frames (Roboflow), fine-tuned **YOLO-NAS** for the `loop` defect, ran it on recorded machine video. Evaluated Jetson Nano and industrial cameras. |
| 2023–2024 | Fabric **fold** detector at work: fine-tuned YOLO-NAS on labelled machine-video frames, trained on a local **RTX 3090** GPU. A second class checks that the inspection lamp is on, so a "no fold" result is not trusted in bad light. The model and images belong to the company and are not published. |
| 2024 | Collected a reference set of ~40 real defect photos across 8 fabric types |
| now | Rebuilt as a clean, reproducible pipeline (this repo): 8 classes, YOLOv8, temporal alert logic, leak-free evaluation |

### Results

| Model | Classes | Images | mAP50 | mAP50-95 |
|---|---|---|---|---|
| YOLO-NAS prototype (2023) | 1 (loop) | — | not measured | not measured |
| YOLO-NAS fold detector (2023–2024) | 1 (fold) + lamp check | — | not published | not published |
| YOLOv8s (this repo) | 8 | labelling in progress | training in progress | training in progress |

*Results will be added after training and evaluation on the labelled set.
No results are claimed until they are measured.*

## Run

```bash
pip install -r requirements.txt
python prepare_dataset.py --src raw_labelled --dst data/fabric_defects
python train.py --model yolov8s.pt --epochs 150 --imgsz 640 --device 0
python detect_video.py --weights runs/fabric/weights/best.pt --source machine.mp4 --show
```

## Fold detection notebook (YOLO-NAS)

[`notebooks/fold_detection_yolo_nas.ipynb`](notebooks/fold_detection_yolo_nas.ipynb) rebuilds the fold detector from scratch, so anyone can reproduce it:

1. Cut machine videos into frames for labelling (one frame every 0.5 s)
2. Download the labelled dataset from Roboflow (API key read from Colab Secrets, never stored in the notebook)
3. Check the dataset: class names, background images, boxes per split
4. Train YOLO-NAS (`yolo_nas_m` on a Colab T4; `yolo_nas_l` with a larger batch on an RTX 3090)
5. Report precision, recall, F1 and mAP@0.5 on a held-out test set at several confidence thresholds
6. Draw predictions next to the labels, and write an annotated demo video

The labelling guide in the notebook asks for 20–30 % background images, including lamp reflections, so the model learns not to box bright spots.

Legacy prototype: `legacy/yolo_nas_infer.py` (needs `super-gradients` and the
2023 checkpoint, which is not published).

## Next steps

- Label ≥ 50 boxes per class, add defect-free frames
- Export to ONNX / TensorRT, measure FPS on Jetson
- Connect the alert to the machine's stop-motion input via relay (GPIO)
