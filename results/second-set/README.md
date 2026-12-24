# Second set (criterion 3): GMDCSA-24 and stock clips on board keypoints, 2026-12-09

Keypoints from the IQ-9075 (`scripts/fall_app.py`, same build as `../caucafall/`), one CSV per
clip in `../board/gmdcsa/` and `../board/stock/`; rules replayed with `scripts/eval_clips.py`.

```
# on the board, inside the container
bash scripts/board/run_set.sh media/gmdcsa results/board/gmdcsa
bash scripts/board/run_set.sh media/stock  results/board/stock
# anywhere
python3 scripts/eval_clips.py test-data/gmdcsa/labels.csv results/board/gmdcsa --out results/board/gmdcsa/eval
python3 scripts/eval_clips.py test-data/stock/labels.csv  results/board/stock  --out results/board/stock/eval
```

Caveat: this set is not held out. GMDCSA-24's activities shaped one rule (the on-their-feet
exception, from a yoga forward bend) and the stock clips two bed-zone fixes.

## GMDCSA-24 (`gmdcsa_eval.csv`), set A: no bed zone

| Group | Result |
|---|---|
| Falls to the floor, alerted inside the clip | 49 of 68 |
| Still down when the clip ended, no alert yet | 17 of 68 |
| Missed | 2 of 68 (S3_Fall_18, S4_Fall_02: falls from a bed to the floor) |
| Alert time after the dataset's fall start (median) | 3.2 s, from 2.1 to 4.1 s |
| Daily activities with a false alert | 3 of 71 |

Clips are 2 to 17 s and often stop a second or two after the fall, before the 2.5 s hold. The
false alerts: S3_ADL_08 (sitting, then lying down to sleep on the floor), S4_ADL_06 (walks in,
straight into push-ups), S2_ADL_14 (sits down on a bed; no bed zone was set, so it counts as
going down fast). Set B (11 falls onto a bed, 10 lie-down clips, `test-data/gmdcsa/labels_bed.csv`)
needs a bed outline per camera view, so it was not scored with a zone. Without one
(`eval_bed_no_zone.csv`, `python3 scripts/eval_clips.py test-data/gmdcsa/labels_bed.csv
results/board/gmdcsa --out results/board/gmdcsa/eval_bed_no_zone`), 6 of 11 falls onto a bed
alerted and 7 of 10 lie-down clips raised a false alert.

## Stock clips (`stock_eval.csv`), Pexels, hand-labeled

| Clip | Expected | Result |
|---|---|---|
| 4052924 | bed exit (stands at 23 s, walks out past the camera) | alerted at 26.2 s, 3.2 s after standing |
| 4049556 | bed exit | missed: the clip ends 2.0 s after she leaves the frame (the exit needs 3 s); `bed-edge` warned at 8.1 s |
| 8860231 | bed-edge (sits up, feet over the near side) | missed: his knees stay over the mattress in the image and his feet are below the frame |
| 9057932 | nothing (gets into bed, sits up) | no alert |
| 8171287, 7530740, 6893304, 8056613 | nothing (seated yoga, picking up a mat, push-ups, exercise) | no alert |

Bed exits from a care-room corner camera remain the weakest-tested part: no public footage
shows one, and the two usable stock clips are close, cinematic shots.

Bed zones redrawn 2026-12-10 after a geometry review (mattress top with perspective, no floor
strip, no wall): 4049556, 4052924, 9057932 and 8860231 in `test-data/stock/labels.csv`, and
8860231's aspect corrected to its real 2732x1440. Re-scored with the same command: every clip
keeps its result; 4052924's `bed-exit` moves from 26.3 s to 26.2 s. 4049556 stays scored from
7 s: the first 4.5 s are the same camera tilted higher, cut before she sits up, so one outline
cannot fit both shots.
