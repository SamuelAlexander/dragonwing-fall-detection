#!/bin/bash
# Criterion 4 proof: run the app on one clip with --mqtt and record everything the broker
# delivers, as a subscriber on the board's host would see it.
# Run on the board's host (not in the container); needs mosquitto and mosquitto-clients.
#
#   ./scripts/board/mqtt_test.sh media/caucafall/FallForwardS6.mp4 out/mqtt [--aspect 1.5]
set -euo pipefail
clip=${1:?clip}; out=${2:?output folder}; shift 2
cd "$(dirname "$0")/../.."
# Plain docker for members of the docker group, sudo otherwise.
DOCKER=(docker)
docker info >/dev/null 2>&1 || DOCKER=(sudo docker)
# The container runs as root and may already own out/: create the folder there and hand
# it to this user, so the subscriber below can write its log.
"${DOCKER[@]}" exec qimsdk-fall bash -c "mkdir -p /home/qimsdk/fall/$out && chown -R $(id -u):$(id -g) /home/qimsdk/fall/$(dirname "$out") /home/qimsdk/fall/$out"
mosquitto_sub -h 127.0.0.1 -v -t 'fall/#' > "$out/mosquitto_sub.log" &
sub=$!
sleep 1
"${DOCKER[@]}" exec qimsdk-fall bash -c "cd /home/qimsdk/fall && python3 scripts/fall_app.py \
  --input $clip --mqtt 127.0.0.1 --topic fall/room-1 --events $out --csv $out/keypoints.csv \
  --view $out/privacy_view.mp4 $*" > "$out/fall_app.log" 2>&1
sleep 2
kill "$sub"
echo "tracks messages: $(grep -c '^fall/room-1/tracks ' "$out/mosquitto_sub.log")"
echo "event messages:  $(grep -c '^fall/room-1/events ' "$out/mosquitto_sub.log")"
grep '^fall/room-1/events ' "$out/mosquitto_sub.log" || true
