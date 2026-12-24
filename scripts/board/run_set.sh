#!/bin/bash
# Run fall_app.py over every clip in a folder, one keypoint CSV per clip (inside the
# QIM SDK 2.1 container). Clips already done are skipped, so an interrupted run resumes.
#
#   scripts/board/run_set.sh IN_DIR OUT_DIR [extra fall_app.py args]
#   e.g. scripts/board/run_set.sh media/caucafall results/board/caucafall --aspect 1.5
set -uo pipefail
in=${1:?input folder of .mp4}; out=${2:?output folder}; shift 2
mkdir -p "$out"
cd "$(dirname "$0")/../.."
for f in "$in"/*.mp4; do
  name=$(basename "$f" .mp4)
  [ -s "$out/$name.csv" ] && continue
  timeout -s KILL 300 python3 scripts/fall_app.py --input "$f" --csv "$out/$name.csv.part" \
    --events "$out/$name" --output "/tmp/fall_run.mp4" "$@" > "$out/$name.log" 2>&1
  status=$?
  if [ $status -eq 0 ] && [ -s "$out/$name.csv.part" ]; then
    mv "$out/$name.csv.part" "$out/$name.csv"
    echo "$name: $(grep '^frames' "$out/$name.log")"
  else
    echo "$name: FAILED (exit $status), see $out/$name.log"
  fi
done
