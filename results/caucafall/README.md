# CAUCAFall on the board (criterion 2), 2026-12-09

Keypoints from the IQ-9075 (`scripts/fall_app.py` in the QIM SDK 2.1 container: RTMDet-m w8a8
and Qualcomm's sample HRNet w8a8 on the HTP, Python IoU tracker, pose confidence floor 0.10),
one CSV per clip in `../board/caucafall_v3/`. The rules replayed on those CSVs on the Mac
(`scripts/eval_clips.py`), so this result can be reproduced without the board.

Split fixed before any result: subjects 1-5 develop and tune, 6-10 held out. The rules were
tuned on subjects 1-5 (Mac reference keypoints) and frozen on 2026-12-09 before the
held-out run; the later duplicate-alert fix changes no clip's result.

```
# on the board, inside the container (clips re-encoded with scripts/to_h264.sh)
bash scripts/board/run_set.sh media/caucafall_dev  results/board/caucafall_v3 --aspect 1.5
bash scripts/board/run_set.sh media/caucafall_eval results/board/caucafall_v3 --aspect 1.5
# anywhere
python3 scripts/eval_clips.py test-data/caucafall/labels_dev.csv  results/board/caucafall_v3 --out results/board/caucafall_v3/eval_dev
python3 scripts/eval_clips.py test-data/caucafall/labels_eval.csv results/board/caucafall_v3 --out results/board/caucafall_v3/eval_heldout
```

| Subjects | Falls alerted | Still down at clip end | Falls missed | Activities with a false alert |
|---|---|---|---|---|
| 1-5 (development) | 17 of 25 | 2 | 6 | 0 of 25 |
| 6-10 (held out) | 22 of 25 | 2 | 1 | 2 of 25 (8 %) |

- Latency from the dataset's first frame labeled "fall" to the alert: held out, median 2.5 s
  (1.8 to 6.8 s, 22 alerts); development, median 2.6 s (2.1 to 4.4 s, 17 alerts).
- "Still down at clip end": the fall triggered and the person was down when the clip stopped,
  before the 2.5 s hold ran out. Not counted as alerts.
- Both false alerts are kneels (S08, S10): kneeling, then bending forward, held for seconds.
- Criterion 2 asked that every fall video alert: 22 of 25 held-out falls did, so it is not fully
  met. The misses on the development subjects are mostly falls that end lying along the
  camera's line of sight, which a single corner camera sees as an upright figure.
- `eval.csv`: every clip, both splits.
