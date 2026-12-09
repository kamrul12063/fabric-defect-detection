# Dataset

Images are **not** in the repository (they come from the factory). Layout
expected by `configs/fabric_defects.yaml`:

```
data/fabric_defects/
  images/{train,val,test}/*.jpg
  labels/{train,val,test}/*.txt     # YOLO format: class cx cy w h (0-1)
```

## Sources

1. **Defect reference photos.** About 40 phone photos of real defects from the
   quality department: hole, loop, needle broken, lycra out/drop/cut, double
   yarn, missing yarn, count mix, oil line, barre, setup mark, star mark, on
   fleece, rib, interlock, pique, terry and single jersey.
2. **Machine video.** Recorded on a running circular knitting machine
   (June 2023). Extract frames with
   `ffmpeg -i video.mp4 -vf fps=2 frames/VID_20230617_%04d.jpg`.

## Labelling guide

| id | class | Includes | Box |
|---|---|---|---|
| 0 | hole | holes, press-off | tight around the hole |
| 1 | loop | loose / dropped loops, wheel-free loops | the loop area |
| 2 | needle_line | vertical line from broken/bent needle | the whole visible line length |
| 3 | lycra_fault | lycra out, drop, cut | affected area |
| 4 | yarn_fault | double yarn, missing yarn, count mix | the course(s) affected |
| 5 | oil_line | oil / grease lines | whole line |
| 6 | barre | barre, setup mark (horizontal stripe) | whole stripe width |
| 7 | star_mark | star / spot marks | tight |

Rules: label **every** visible instance; do not label lint or shadows; keep
at least 50 boxes per class before trusting the per-class mAP. Add about 10 %
defect-free images (empty `.txt`) to reduce false alarms.
