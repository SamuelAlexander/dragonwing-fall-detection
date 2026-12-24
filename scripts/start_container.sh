#!/bin/bash
# Start (or recreate) the QIM SDK 2.1 Python container for the fall and bed-exit monitor.
#
# Adds four things to Qualcomm's documented `docker run`:
#   1. every USB (UVC) webcam node found right now, passed with --device, so any
#      C270 / MX Brio / similar camera works without editing the CDI file
#      (Qualcomm's CDI only lists the on-board /dev/video32 and /dev/video33);
#   2. this project folder, mounted at /home/qimsdk/fall;
#   3. the host's libmosquitto, which IMSDK's MQTT publisher needs and the image lacks;
#   4. Pillow inside the container, for the privacy view's text.
# Plug the webcam in BEFORE running this; a camera plugged in later needs a restart.
#
# Usage (on the board): ./scripts/start_container.sh [project_dir]
set -euo pipefail

NAME=qimsdk-fall   # own name: other projects on this board run qimsdk21
IMAGE=artifacts.codelinaro.org/iot-solutions-microservices/qimsdk-python:latest
PROJECT=${1:-$(cd "$(dirname "$0")/.." && pwd)}   # default: the repository this script is in
SAMPLES=$HOME/Downloads/qimsdk_samples

# Plain docker for members of the docker group, sudo otherwise.
DOCKER=(docker)
docker info >/dev/null 2>&1 || DOCKER=(sudo docker)

# UVC capture nodes: skip Qualcomm's camera-stack nodes (cam-req-mgr, cam_sync)
# and the on-board video32/33 that the CDI file already passes through.
CAM_ARGS=()
for dev in /sys/class/video4linux/video*; do
  node=/dev/$(basename "$dev")
  name=$(cat "$dev/name" 2>/dev/null || true)
  case "$name" in cam-req-mgr|cam_sync|"") continue ;; esac
  case "$node" in /dev/video32|/dev/video33) continue ;; esac
  echo "webcam node: $node ($name)"
  CAM_ARGS+=(--device "$node")
done

# IMSDK's MQTT adaptor (qtimsgpub protocol=mqtt) loads libmosquitto.so.1, which the
# image doesn't ship. Lend it the host's copy (sudo apt install libmosquitto1).
MQTT_ARGS=()
LIBMOSQ=/usr/lib/aarch64-linux-gnu/libmosquitto.so.1
if [ -e "$LIBMOSQ" ]; then
  MQTT_ARGS=(-v "$(readlink -f "$LIBMOSQ")":"$LIBMOSQ":ro)
fi

"${DOCKER[@]}" rm -f "$NAME" >/dev/null 2>&1 || true
"${DOCKER[@]}" run -it -d --net host -e WAYLAND_DISPLAY=wayland-0 \
  --env-file /etc/docker/env/qimsdk.env \
  -v "$SAMPLES":/home/qimsdk/Downloads/qimsdk_samples \
  -v "$PROJECT":/home/qimsdk/fall \
  --device qualcomm.com/device=qimsdk "${CAM_ARGS[@]}" \
  "${MQTT_ARGS[@]}" \
  -h "$NAME" --name "$NAME" "$IMAGE"
# The privacy view draws its labels in Montserrat with Pillow, which the image lacks.
"${DOCKER[@]}" exec "$NAME" pip install -q --break-system-packages --root-user-action=ignore pillow
echo "started $NAME; enter with: ${DOCKER[*]} exec -it $NAME bash"
