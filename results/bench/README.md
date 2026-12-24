# Benchmarks (criterion 5), IQ-9075, 2026-12-09

CPU governor pinned to `performance` on all eight cores for every run below, reset to
`schedutil` afterwards. Per-model runs: 5 warm-up runs, then 50 timed runs, mean / p50 / p90.

## Per model, invoke only (`bench_log.csv`)

Board host, Python venv with `ai-edge-litert` 2.1.6 and the host's QNN TFLite delegate
(QAIRT 2.46, the version every published IQ-9075 number in this series used). Random input of
the model's type; the first HTP run (load and graph preparation) is reported separately.

```
QNN_DELEGATE=/usr/lib/libQnnTFLiteDelegate.so venv/bin/python scripts/bench.py \
  --model <model> --backend htp|cpu [--perf-mode 1] [--threads 8] --label <label>
```

| Model (w8a8) | HTP, default perf mode | HTP, `htp_performance_mode=1` | CPU, 8 threads | First HTP run |
|---|---|---|---|---|
| RTMDet-m person detector, 640x640 | 12.20 ms | 7.93 ms | 87.68 ms | 4.1 s |
| YOLOX (Qualcomm's sample), 640x640 | 5.15 ms | 3.23 ms | 34.92 ms | 1.1 s |
| HRNet pose (Qualcomm's sample), 256x192 | 2.08 ms | 1.34 ms | 21.54 ms | 2.1 s |

The `htp_performance_mode=1` rows were logged as "burst" at first; the label was renamed
to the setting itself (the numbers are unchanged).

RTMDet's `GatherNd` op does not run on the HTP (458 of 459 nodes delegated, 3 partitions).

## Full pipeline, end to end

`scripts/fall_app.py` in the QIM SDK 2.1 container (QAIRT 2.50), HTP at its default perf mode,
decode, RTMDet, crops, HRNet, Python join and rules, debug encode, all included. Wall time from
the first detection to the end of the file.

| Input | What runs | FPS | Log |
|---|---|---|---|
| Qualcomm's sample `video.mp4`, 1920x1080, 3,056 frames, 4.6 crops a frame | the app | 50.4 | `pipeline_1080p.log` |
| same, on 2026-12-16 | the app with the live privacy view (drawn at 960x540, brand v4 drawing) | 50.4 | `pipeline_1080p_view_2026-12-16.log` |
| same, on 2026-12-16 | the app, no view | 50.8 | `pipeline_1080p_noview_2026-12-16.log` |
| CAUCAFall S06 "Fall forward", 720x480, 202 frames | the app | 49.2 | `pipeline_caucafall.log` |
| same `video.mp4`, first 300 frames | CPU baseline: `scripts/pose_ref.py --detector rtmdet`, LiteRT, 8 threads, person crops only, OpenCV decode | 10.5 | `pipeline_cpu_1080p.log` |

Commands, inside the container on the board (`V` is Qualcomm's sample `video.mp4`):

```
python3 scripts/fall_app.py --input $V --csv /tmp/b1.csv --output /tmp/b1.mp4 > results/board/bench/pipeline_1080p.log 2>&1
python3 scripts/fall_app.py --input $V --csv /tmp/b2.csv --output /tmp/b2.mp4 --view /tmp/b2_view.mp4 > results/board/bench/pipeline_1080p_view.log 2>&1
```

The view and no-view pair was timed again on 2026-12-16 (board freshly booted, idle at
34.6 C on its hottest thermal zone, no worker job since boot), with the view's brand v4 drawing
(label plates, the status chip; this video has no bed zone): 50.4 FPS with the view, 50.8 FPS
without it, run back to back with the two 2026-12-15 commands below and the logs copied out of the container. Those are the numbers the
README quotes. Earlier pairs, all kept:

| Date | Drawing | View on | View off | Logs |
|---|---|---|---|---|
| 2026-12-09 | old, simpler drawing | 50.7 | 50.4 | `pipeline_1080p_view.log`, `pipeline_1080p.log` |
| 2026-12-15 | brand v4 | 49.8 | 50.4 | `pipeline_1080p_view_v4.log`, `pipeline_1080p_noview_v4.log` |
| 2026-12-16 | brand v4, same code as 2026-12-15 | 50.4 | 50.8 | `pipeline_1080p_view_2026-12-16.log`, `pipeline_1080p_noview_2026-12-16.log` |

The same code ran 0.6 FPS faster with the view on and 0.4 FPS faster without it on 2026-12-16
than on 2026-12-15, so day-to-day spread is about half a frame a second, as large as the
view's cost (0.4 to 0.6 FPS). All runs pass `--output` explicitly, like the 2026-12-09 runs.
A first 2026-12-15 view run that wrote the debug video and the view to the same file
(50.1 FPS) was discarded:

```
python3 scripts/fall_app.py --input $V --csv /tmp/b2.csv --output /tmp/b2.mp4 --view /tmp/b2_view.mp4 > /tmp/pipeline_1080p_view_v4.log 2>&1
python3 scripts/fall_app.py --input $V --csv /tmp/b_noview.csv --output /tmp/b_noview.mp4 > /tmp/pipeline_1080p_noview_v4.log 2>&1
```

The 2026-12-09 runs were made before the debug video became opt-in later that day, so both include the debug
encode (`--output`; the `qtivoverlay` lines in the logs). The current default path, with the
view and MQTT and without the debug video, measured 49.6 FPS on the same video
(`../board/readme_runs/mqtt_long.log`).

## The view with a bed zone (2026-12-24)

Pexels 4052924 (README Step 5, 1920x1080, 697 frames), governor pinned, two rounds of three
configurations in turn (`bed_zone_view_2026-12-24.log`):

| What runs | Zone shaded on every frame (before) | Zone shaded once per color (now) |
|---|---|---|
| bed zone and view | 29.3, 28.8 FPS | 52.9, 52.3 FPS |
| bed zone, no view | 52.4, 52.3 FPS | 53.2, 52.9 FPS |
| view, no bed zone | 52.5, 52.4 FPS | 52.2, 52.8 FPS |

Drawing a frame of this clip took 25.81 ms before and 2.67 ms now, and all 697 frames are the same
pixel for pixel. The 1080p timings above missed this because that video has no bed zone.

## Notes

- Daisy-chain FPS (the IM SDK 1.6 note): two models in a chain still run at 50 FPS at 1080p,
  above a camera's 30 FPS. HRNet runs once per detection, including non-person boxes (about
  4.6 crops a frame on the sample video), because crops cannot be filtered before
  `qtimetamux` in 2.1 (see `scripts/fall_app.py`).
- An earlier run with the privacy view drawn at full 1080p held the app to 20.6 FPS; drawing
  it at 960x540 removed the cost.
