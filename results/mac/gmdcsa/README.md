# GMDCSA-24 on the Mac reference, YOLOX detector (2026-12-09)

Smoke grade: keypoints from `scripts/pose_ref.py` (the board's w8a8 tflites on the Mac CPU, every
2nd frame of the 60 FPS clips), not from the board. Set A only (`test-data/gmdcsa/labels.csv`:
68 falls to the floor, 71 daily activities, no bed zone).

```
.venv/bin/python scripts/pose_ref.py "<clip>.mp4" results/mac/gmdcsa/S<s>_<Fall|ADL>_<nn>.csv --stride 2
.venv/bin/python scripts/eval_clips.py test-data/gmdcsa/labels.csv results/mac/gmdcsa --out results/mac/gmdcsa/eval
```

| Rules | Falls alerted in clip | Pending at clip end | Falls missed | False alerts (71) |
|---|---|---|---|---|
| First run (3 s hold) | 6 of 68 | 44 | 18 | 1, then 0 after the on-feet rule |
| Current rules (2.5 s hold, re-run 2026-12-09) | 10 of 68 | 41 | 17 | 2 (S2_ADL_13, S4_ADL_05) |

`eval.csv` and `eval.json` always hold the latest re-run.

- "Pending at clip end": the fall triggered and the person was still down when the clip stopped.
  The alert needs 3 s down; the median clip runs 3.8 s past the labeled fall start, and the fall
  itself takes part of that. These are not counted as alerts.
- The 18 misses are a detector failure, not a rule failure: YOLOX scores a person lying on the
  floor at 0.05 or less (six clips checked at their last frame: 0.00 to 0.05), float YOLOX the
  same (0.00 to 0.05), so the fallen person drops out of the track. The RTMDet-m person detector
  in AI Hub's HRNetPose bundle scores the same frames 0.27 to 0.61. See `../gmdcsa_rtmdet/`.
  Re-measured 2026-12-10 on the last frame of all 17 falls YOLOX missed
  (`detector_last_frame.log`, `scripts/trace_numbers.py detectors`): YOLOX median 0.04 (float
  0.06), below 0.4 on 16 of 17; RTMDet median 0.39, at or above 0.25 on 16 of 17. The README
  uses those.
- The one false alert in the first run (S2_ADL_04, yoga standing forward bend held for seconds)
  led to the "on their feet" rule: torso tipped but legs straight and vertical under the hips
  is not down. That makes GMDCSA-24's activities no longer a held-out test for false alerts.
