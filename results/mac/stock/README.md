# Stock clips on the Mac reference (2026-12-09)

Smoke grade: keypoints from `scripts/pose_ref.py` (the board's w8a8 tflites on the Mac CPU), not
from the board. The evaluation for the README uses board keypoints.

```
.venv/bin/python scripts/pose_ref.py ~/Datasets/fall-stock/<id>.mp4 results/mac/stock/<id>.csv
.venv/bin/python scripts/eval_clips.py test-data/stock/labels.csv results/mac/stock --out results/mac/stock/eval
```

Result: 6 of 8 clips right, no false alerts on the five bait clips (push-ups, yoga, exercise with a
panning camera, bending to pick up a mat, getting into bed). The two misses:

- 4049556 (bed exit): the clip ends 2.0 s after she leaves the frame and the exit needs the bed
  empty for 3 s. The `bed-edge` warning fired at 8.0 s. Inconclusive rather than a rule failure.
- 8860231 (bed edge): the camera faces the bed's long side, so his knees stay over the mattress
  in the image and his feet are below the frame. A 2D bed zone cannot see legs go over the near
  side. A camera placed beside the head or foot of the bed avoids this; record it in the README's
  placement advice.

Findings that changed the rules:
- YOLOX does not find a person lying under a blanket (8860231, 0 to 15 s): someone who first
  appears inside the bed zone with nobody in view just before counts as already in bed.
- Seated on a high bed facing the camera, the thighs point at the lens and the 2D knee angle looks
  straight (4049556): standing now also needs the thigh about as long as the shin in the image.
- Push-ups (6893304) raised a false fall before falls had to start from upright.
- Three of four bed polygons drawn from a grid were too low; they were corrected against the frame
  (rendered with the polygon) before the final run.
