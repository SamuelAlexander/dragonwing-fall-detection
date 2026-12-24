# GMDCSA-24 on the Mac reference, RTMDet person detector (2026-12-09)

Same as `../gmdcsa/` but with the RTMDet-m person detector from AI Hub's HRNetPose w8a8 bundle
at confidence 0.25 (YOLOX: 0.4). Smoke grade: Mac CPU, every 2nd frame, not the board.

```
.venv/bin/python scripts/pose_ref.py "<clip>.mp4" results/mac/gmdcsa_rtmdet/S<s>_<Fall|ADL>_<nn>.csv --stride 2 --detector rtmdet --min-conf 0.25
.venv/bin/python scripts/eval_clips.py test-data/gmdcsa/labels.csv results/mac/gmdcsa_rtmdet --out results/mac/gmdcsa_rtmdet/eval
```

| Detector, rules | Falls alerted in clip | Pending at clip end | Falls missed | False alerts (71 activities) |
|---|---|---|---|---|
| YOLOX, 0.4, 3 s hold | 6 of 68 | 44 | 18 | 0 |
| RTMDet, 0.25, 3 s hold | 38 of 68 | 29 | 1 | 3 |
| YOLOX, 0.4, current rules (2.5 s hold) | 10 of 68 | 41 | 17 | 2 |
| RTMDet, 0.25, current rules (2.5 s hold) | 52 of 68 | 15 | 1 | 4 |

`eval.csv` and `eval.json` hold the latest re-run. The 2.5 s hold was tuned on CAUCAFall
subjects 1-5, not here; its one extra false alert is S4_ADL_05, the same push-up session as
S4_ADL_06 from a second camera view.

The three false alerts in the 3 s run are people getting down on the floor on purpose:
- S2_ADL_16: reads, throws the newspaper, lies down to sleep on the floor.
- S3_ADL_08: from sitting to lying down to sleep on the floor.
- S4_ADL_06: walks in and goes straight into push-ups.

In all three the torso goes from upright to horizontal in 0.3 to 0.6 s and stays down, which is
what a fall looks like to a pose-only rule. YOLOX had no false alerts only because it lost these
people once they were on the floor. Not tuned away: GMDCSA-24's activities already shaped one
rule, and a speed threshold would not separate these from falls. The README should say that
deliberately lying down on the floor alerts.
