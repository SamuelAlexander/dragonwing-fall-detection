# M5: detection into HRNet pose on the NPU, keypoints into Python (2026-12-09)

Criterion 1 proof. IQ-9075, QIM SDK 2.1 container (`qimsdk-python:latest`, image 92fe270aeda4),
CAUCAFall subject 6 "Fall forward" (held-out subject; not used for tuning), re-encoded to
H.264 with `scripts/to_h264.sh`. Smoke grade: governor not pinned, one run.

```
docker exec qimsdk-fall bash -c "cd /home/qimsdk/fall && python3 scripts/fall_app.py \
  --input media/FallForwardS6.mp4 --aspect 1.5 --csv out/s6_app.csv --events out/s6_app \
  --output out/s6_app.mp4"
```

- Detector: RTMDet-m w8a8 (AI Hub HRNetPose bundle, v0.68.0); pose: Qualcomm's sample
  `hrnet_pose_quantized.tflite`; both on the HTP through the QNN TFLite delegate. RTMDet's
  `GatherNd` op is not supported on the HTP: 458 of 459 nodes delegated, 3 partitions.
- `FallForwardS6.csv`: 202 frames, 197 person boxes, 179 with 17 keypoints (columns as
  `scripts/pose_ref.py`). `events.jsonl`: one `fall` at 7.4 s; the dataset's first fall frame
  is at 4.15 s, so the alert came 3.25 s after it.
- 67.6 FPS end to end for the 720x480 clip, including the debug encode (`fall_app.log`).
- Board keypoints agree with the CPU reference to a median of 1 to 2 px per keypoint on the
  first frame (worst 4.9 px); keypoints are normalized to the parent box (`imsdk_pose.py`).
  Re-checked 2026-12-10 with `scripts/trace_numbers.py`, this did not reproduce: on the
  current build (RTMDet boxes) the first frame is 2.8 px median, worst 3.7 px, and 4.1 px over
  the whole clip (`../../explainers/trace.log`). The README uses those.
