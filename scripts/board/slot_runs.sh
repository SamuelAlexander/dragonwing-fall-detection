#!/bin/bash
# The checks for one board slot, on the board's host, from the repo root. Each step logs to
# results/board/readme_runs/ and the script stops at the first failure.
#   1. README Step 3, verbatim (the default path without --output must not hang)
#   2. README Step 5, verbatim
#   3. the MQTT test on Qualcomm's 3,056-frame sample video (poses must last to the end)
#   4. text pushed into qtimetamux from Python: crops? overlay boxes?
# Needs FallForwardS6.avi copied to the repo root first.
set -euo pipefail
cd "$(dirname "$0")/../.."
log=results/board/readme_runs
mkdir -p "$log"
X="sudo docker exec qimsdk-fall"
$X bash -c "mkdir -p /home/qimsdk/fall/out && chown -R $(id -u):$(id -g) /home/qimsdk/fall/out /home/qimsdk/fall/results"

echo "== 1. Step 3" | tee "$log/step3.log"
./scripts/to_h264.sh media/caucafall FallForwardS6.avi >> "$log/step3.log"
timeout 180 $X python3 /home/qimsdk/fall/scripts/fall_app.py \
  --input /home/qimsdk/fall/media/caucafall/FallForwardS6.mp4 --aspect 1.5 \
  --csv /home/qimsdk/fall/out/s6.csv --events /home/qimsdk/fall/out/s6 \
  --view /home/qimsdk/fall/out/s6_privacy.mp4 2>&1 | grep -E "^EVENT|^frames|Traceback|ERROR" | tee -a "$log/step3.log"

echo "== 2. Step 5" | tee "$log/step5.log"
[ -s 4052924.mp4 ] || curl -sL -o 4052924.mp4 https://www.pexels.com/download/video/4052924/
./scripts/to_h264.sh media/stock 4052924.mp4 >> "$log/step5.log"
timeout 300 $X python3 /home/qimsdk/fall/scripts/fall_app.py \
  --input /home/qimsdk/fall/media/stock/4052924.mp4 --aspect 1.778 \
  --bed 0,0.5,0.42,0.5,0.6,0.6,1,0.58,1,1,0,1 --events /home/qimsdk/fall/out/bed \
  --view /home/qimsdk/fall/out/bed_privacy.mp4 2>&1 | grep -E "^EVENT|^frames|Traceback|ERROR" | tee -a "$log/step5.log"

echo "== 3. MQTT, long clip" | tee "$log/mqtt_long.log"
timeout 600 ./scripts/board/mqtt_test.sh /home/qimsdk/Downloads/qimsdk_samples/media/video.mp4 out/mqtt_long | tee -a "$log/mqtt_long.log"
grep "^frames" out/mqtt_long/fall_app.log | tee -a "$log/mqtt_long.log"
python3 - out/mqtt_long/keypoints.csv <<'EOF' | tee -a "$log/mqtt_long.log"
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
n = max(int(r["frame"]) for r in rows) + 1
with_pose = {int(r["frame"]) for r in rows if r["track"] != "-1" and float(r["k5_s"] or 0) > 0}
for a, b in ((0, 500), (500, 1500), (1500, 2500), (2500, n)):
    print(f"frames {a}-{b}: {sum(a <= f < b for f in with_pose)} with a pose")
EOF

echo "== 4. qtimetamux from Python" | tee "$log/metamux.log"
timeout 180 $X python3 /home/qimsdk/fall/scripts/board/metamux_appsrc_test.py \
  /home/qimsdk/fall/media/caucafall/FallForwardS6.mp4 /home/qimsdk/fall/out/metamux.mp4 2>&1 \
  | grep -E "^detection buffers|Traceback|ERROR" | tee -a "$log/metamux.log"
echo done
